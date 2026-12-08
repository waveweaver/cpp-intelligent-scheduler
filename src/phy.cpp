#include "sched/phy.hpp"

#include <algorithm>
#include <cmath>

namespace sched {

Channel::Channel(CqiTrace trace, int n_rbg, double sigma_db, double rho, uint64_t seed)
    : trace_(std::move(trace)),
      sigma_db_(sigma_db),
      rho_(rho),
      rng_(seed),
      fading_db_(static_cast<std::size_t>(n_rbg)),
      cqi_(static_cast<std::size_t>(n_rbg)) {
    trace_.validate();
    for (auto& f : fading_db_) f = sigma_db_ * normal_(rng_);
    step(0);
}

void Channel::step(int64_t tti) {
    wideband_ = trace_.at(tti);
    const double innovation = sigma_db_ * std::sqrt(1.0 - rho_ * rho_);
    for (std::size_t k = 0; k < fading_db_.size(); ++k) {
        fading_db_[k] = rho_ * fading_db_[k] + innovation * normal_(rng_);
        const double c = std::round(wideband_ + fading_db_[k] / 2.0);  // ~2 dB per CQI step
        cqi_[k] = static_cast<uint8_t>(std::clamp(c, 0.0, 15.0));
    }
}

}  // namespace sched
