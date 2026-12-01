#include "sched/learned.hpp"

#include <algorithm>
#include <cmath>

namespace sched {

std::array<float, kLearnedFeatures> learned_features(const UeView& ue, double rate_bits) {
    const double avg = std::max(ue.avg_bits_per_tti, 1.0);
    const double urgency = ue.deadline_tti > 0
                               ? static_cast<double>(ue.hol_delay_tti) / ue.deadline_tti
                               : ue.hol_delay_tti / 100.0;
    return {static_cast<float>(rate_bits / 1000.0),
            static_cast<float>(std::log1p(avg / 1000.0)),
            static_cast<float>(std::log1p(rate_bits / avg)),
            static_cast<float>(std::min(urgency, 5.0)),
            static_cast<float>(std::log1p(ue.queued_bytes / 1000.0)),
            ue.cls == TrafficClass::eMBB ? 1.0f : 0.0f,
            ue.cls == TrafficClass::MTC ? 1.0f : 0.0f,
            ue.cls == TrafficClass::URLLC ? 1.0f : 0.0f};
}

void LearnedScheduler::begin_slot(const SlotContext& ctx) {
    if (mode_ != InferenceMode::Fp32Fused) return;
    const int h = model_.n_hidden();
    first_ue_ = ctx.ues.data();
    partial_.resize(ctx.ues.size() * static_cast<std::size_t>(h));
    for (std::size_t u = 0; u < ctx.ues.size(); ++u) {
        // Features of this UE with the RBG-dependent ones (0 = rate, 2 = pf) zeroed.
        auto f = learned_features(ctx.ues[u], 0.0);
        f[2] = 0.0f;
        for (int j = 0; j < h; ++j) {
            float acc = model_.b1(j);
            for (int i = 0; i < kLearnedFeatures; ++i) acc += model_.w1(j, i) * f[static_cast<std::size_t>(i)];
            partial_[u * static_cast<std::size_t>(h) + static_cast<std::size_t>(j)] = acc;
        }
    }
}

double LearnedScheduler::metric(const UeView& ue, double rate_bits) {
    if (mode_ == InferenceMode::Fp32Fused) {
        const auto u = static_cast<std::size_t>(&ue - first_ue_);
        const int h = model_.n_hidden();
        const float rate = static_cast<float>(rate_bits / 1000.0);
        const float pf = static_cast<float>(std::log1p(rate_bits / std::max(ue.avg_bits_per_tti, 1.0)));
        const float* p = &partial_[u * static_cast<std::size_t>(h)];
        float out = model_.b2();
        for (int j = 0; j < h; ++j) {
            const float a = p[j] + model_.w1(j, 0) * rate + model_.w1(j, 2) * pf;
            out += model_.w2(j) * std::max(a, 0.0f);
        }
        return out;
    }
    const auto f = learned_features(ue, rate_bits);
    return mode_ == InferenceMode::Int8 ? model_.forward_int8(f) : model_.forward(f);
}

}  // namespace sched
