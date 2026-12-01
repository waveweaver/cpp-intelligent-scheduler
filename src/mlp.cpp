#include "sched/mlp.hpp"

#include <algorithm>
#include <cmath>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>

namespace sched {

namespace {

float max_abs(std::span<const float> v) {
    float m = 0.0f;
    for (float x : v) m = std::max(m, std::abs(x));
    return m;
}

int8_t to_int8(float x, float inv_scale) {
    const float q = std::round(x * inv_scale);
    return static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
}

}  // namespace

Mlp::Mlp(int n_in, int n_hidden)
    : n_in_(n_in),
      n_hidden_(n_hidden),
      w1_(static_cast<std::size_t>(n_in * n_hidden)),
      b1_(static_cast<std::size_t>(n_hidden)),
      w2_(static_cast<std::size_t>(n_hidden)),
      h_(static_cast<std::size_t>(n_hidden)),
      qx_(static_cast<std::size_t>(n_in)),
      qh_(static_cast<std::size_t>(n_hidden)) {}

std::size_t Mlp::n_params() const {
    return n_in_ == 0 ? 0 : w1_.size() + b1_.size() + w2_.size() + 1;
}

std::vector<float> Mlp::params() const {
    std::vector<float> p;
    p.reserve(n_params());
    p.insert(p.end(), w1_.begin(), w1_.end());
    p.insert(p.end(), b1_.begin(), b1_.end());
    p.insert(p.end(), w2_.begin(), w2_.end());
    p.push_back(b2_);
    return p;
}

void Mlp::set_params(std::span<const float> p) {
    if (p.size() != n_params()) throw std::invalid_argument("Mlp::set_params: size mismatch");
    auto it = p.begin();
    std::copy_n(it, w1_.size(), w1_.begin());
    it += static_cast<std::ptrdiff_t>(w1_.size());
    std::copy_n(it, b1_.size(), b1_.begin());
    it += static_cast<std::ptrdiff_t>(b1_.size());
    std::copy_n(it, w2_.size(), w2_.begin());
    it += static_cast<std::ptrdiff_t>(w2_.size());
    b2_ = *it;
    quantize();
}

float Mlp::forward(std::span<const float> x) const {
    float out = b2_;
    for (int j = 0; j < n_hidden_; ++j) {
        const float* w = &w1_[static_cast<std::size_t>(j * n_in_)];
        float acc = b1_[static_cast<std::size_t>(j)];
        for (int i = 0; i < n_in_; ++i) acc += w[i] * x[static_cast<std::size_t>(i)];
        out += w2_[static_cast<std::size_t>(j)] * std::max(acc, 0.0f);
    }
    return out;
}

void Mlp::quantize() {
    q_w1_.resize(w1_.size());
    s_w1_.resize(static_cast<std::size_t>(n_hidden_));
    for (int j = 0; j < n_hidden_; ++j) {
        std::span<const float> row(&w1_[static_cast<std::size_t>(j * n_in_)],
                                   static_cast<std::size_t>(n_in_));
        const float s = std::max(max_abs(row), 1e-12f) / 127.0f;
        s_w1_[static_cast<std::size_t>(j)] = s;
        for (int i = 0; i < n_in_; ++i)
            q_w1_[static_cast<std::size_t>(j * n_in_ + i)] = to_int8(row[static_cast<std::size_t>(i)], 1.0f / s);
    }
    s_w2_ = std::max(max_abs(w2_), 1e-12f) / 127.0f;
    q_w2_.resize(w2_.size());
    for (std::size_t j = 0; j < w2_.size(); ++j) q_w2_[j] = to_int8(w2_[j], 1.0f / s_w2_);
}

float Mlp::forward_int8(std::span<const float> x) const {
    const float sx = std::max(max_abs(x), 1e-12f) / 127.0f;
    for (int i = 0; i < n_in_; ++i)
        qx_[static_cast<std::size_t>(i)] = to_int8(x[static_cast<std::size_t>(i)], 1.0f / sx);
    float hmax = 0.0f;
    for (int j = 0; j < n_hidden_; ++j) {
        const int8_t* w = &q_w1_[static_cast<std::size_t>(j * n_in_)];
        int32_t acc = 0;
        for (int i = 0; i < n_in_; ++i)
            acc += static_cast<int32_t>(w[i]) * static_cast<int32_t>(qx_[static_cast<std::size_t>(i)]);
        const float v = static_cast<float>(acc) * sx * s_w1_[static_cast<std::size_t>(j)] +
                        b1_[static_cast<std::size_t>(j)];
        h_[static_cast<std::size_t>(j)] = std::max(v, 0.0f);
        hmax = std::max(hmax, h_[static_cast<std::size_t>(j)]);
    }
    const float sh = std::max(hmax, 1e-12f) / 127.0f;
    int32_t acc = 0;
    for (int j = 0; j < n_hidden_; ++j) {
        const int8_t qh = to_int8(h_[static_cast<std::size_t>(j)], 1.0f / sh);
        acc += static_cast<int32_t>(q_w2_[static_cast<std::size_t>(j)]) * qh;
    }
    return static_cast<float>(acc) * sh * s_w2_ + b2_;
}

std::size_t Mlp::float_bytes() const { return n_params() * sizeof(float); }

std::size_t Mlp::int8_bytes() const {
    // int8 weights + float biases + float scales
    return q_w1_.size() + q_w2_.size() + (b1_.size() + 1 + s_w1_.size() + 1) * sizeof(float);
}

void Mlp::save(std::ostream& os) const {
    os << "mlp " << n_in_ << ' ' << n_hidden_ << '\n';
    os.precision(9);
    for (float v : params()) os << v << '\n';
}

Mlp Mlp::load(std::istream& is) {
    std::string tag;
    int n_in = 0, n_hidden = 0;
    if (!(is >> tag >> n_in >> n_hidden) || tag != "mlp") throw std::runtime_error("bad mlp file");
    Mlp m(n_in, n_hidden);
    std::vector<float> p(m.n_params());
    for (auto& v : p)
        if (!(is >> v)) throw std::runtime_error("truncated mlp file");
    m.set_params(p);
    return m;
}

}  // namespace sched
