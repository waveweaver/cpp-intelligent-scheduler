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

double LearnedScheduler::metric(const UeView& ue, double rate_bits) {
    const auto f = learned_features(ue, rate_bits);
    return int8_ ? model_.forward_int8(f) : model_.forward(f);
}

}  // namespace sched
