// A small multilayer perceptron with float and int8 inference, written from scratch.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <span>
#include <vector>

namespace sched {

// Dense ReLU network: in -> hidden (ReLU) -> 1. Weights are row-major [out][in].
class Mlp {
public:
    Mlp() = default;
    Mlp(int n_in, int n_hidden);

    [[nodiscard]] int n_in() const { return n_in_; }
    [[nodiscard]] int n_hidden() const { return n_hidden_; }
    [[nodiscard]] std::size_t n_params() const;

    // Flat parameter vector [w1, b1, w2, b2] - the search space for the trainer.
    [[nodiscard]] std::vector<float> params() const;
    void set_params(std::span<const float> p);

    // Float forward pass for one input vector.
    [[nodiscard]] float forward(std::span<const float> x) const;

    // Build the int8 copy: symmetric per-output-row weight scales; call after set_params.
    void quantize();
    // Int8 forward pass: the input is quantized with one dynamic scale, layer-1 dot products
    // accumulate in int32, the hidden activations are re-quantized, layer 2 likewise.
    [[nodiscard]] float forward_int8(std::span<const float> x) const;

    // Read-only weight access for fused evaluation (see LearnedScheduler).
    [[nodiscard]] float w1(int j, int i) const { return w1_[static_cast<std::size_t>(j * n_in_ + i)]; }
    [[nodiscard]] float b1(int j) const { return b1_[static_cast<std::size_t>(j)]; }
    [[nodiscard]] float w2(int j) const { return w2_[static_cast<std::size_t>(j)]; }
    [[nodiscard]] float b2() const { return b2_; }

    [[nodiscard]] std::size_t float_bytes() const;
    [[nodiscard]] std::size_t int8_bytes() const;

    void save(std::ostream& os) const;
    static Mlp load(std::istream& is);

private:
    int n_in_ = 0, n_hidden_ = 0;
    std::vector<float> w1_, b1_, w2_;
    float b2_ = 0.0f;
    // int8 copies
    std::vector<int8_t> q_w1_, q_w2_;
    std::vector<float> s_w1_;  // per hidden unit
    float s_w2_ = 1.0f;
    // scratch buffers reused across calls (forward is called per UE per RBG)
    mutable std::vector<float> h_;
    mutable std::vector<int8_t> qx_, qh_;
};

}  // namespace sched
