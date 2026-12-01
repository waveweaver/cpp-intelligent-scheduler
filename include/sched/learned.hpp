// Learned scheduling policy: an MLP scores every (UE, RBG) pair; the greedy loop picks the
// highest score, exactly like the hand-written metrics.
#pragma once

#include <array>

#include "sched/mlp.hpp"
#include "sched/scheduler.hpp"

namespace sched {

inline constexpr int kLearnedFeatures = 8;

// Features for one (UE, RBG) pair, all roughly in [0, 5]:
//   0 rate          RBG bits for this UE / 1000
//   1 avg           log1p(EWMA delivered bits per TTI / 1000)
//   2 pf            log1p(rate / avg)               - the PF metric, log-compressed
//   3 urgency       HOL delay / deadline (deadline flows) or HOL / 100 ms, capped at 5
//   4 backlog       log1p(queued bytes / 1000)
//   5..7            traffic class one-hot (eMBB, MTC, URLLC)
std::array<float, kLearnedFeatures> learned_features(const UeView& ue, double rate_bits);

// Inference modes:
//   Fp32       plain forward pass per (UE, RBG) pair
//   Fp32Fused  features 1 and 3..7 do not depend on the RBG, so their first-layer
//              contribution is computed once per UE per TTI; each (UE, RBG) pair then costs
//              2 x hidden multiply-adds plus the output layer. Same result as Fp32.
//   Int8       int8 forward pass per pair (dynamic input quantization)
enum class InferenceMode { Fp32, Fp32Fused, Int8 };

class LearnedScheduler final : public GreedyMetricScheduler {
public:
    LearnedScheduler(Mlp model, InferenceMode mode) : model_(std::move(model)), mode_(mode) {}
    [[nodiscard]] std::string_view name() const override {
        switch (mode_) {
            case InferenceMode::Int8: return "Learned-int8";
            case InferenceMode::Fp32Fused: return "Learned-fp32-fused";
            default: return "Learned-fp32";
        }
    }
    [[nodiscard]] std::size_t state_bytes() const override {
        return GreedyMetricScheduler::state_bytes() + partial_.capacity() * sizeof(float) +
               (mode_ == InferenceMode::Int8 ? model_.int8_bytes() : model_.float_bytes());
    }
    [[nodiscard]] const Mlp& model() const { return model_; }

protected:
    double metric(const UeView& ue, double rate_bits) override;
    void begin_slot(const SlotContext& ctx) override;

private:
    Mlp model_;
    InferenceMode mode_;
    const UeView* first_ue_ = nullptr;
    std::vector<float> partial_;  // [ue][hidden] first-layer sums of the per-UE features
};

}  // namespace sched
