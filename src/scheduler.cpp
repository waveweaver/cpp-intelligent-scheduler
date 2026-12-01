#include "sched/scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sched {

namespace {
constexpr double kMinAvgBits = 1.0;  // avoids division by zero for UEs never served
}

void RoundRobin::schedule(const SlotContext& ctx, std::span<int32_t> owner) {
    const auto n = ctx.ues.size();
    if (n == 0) {
        std::fill(owner.begin(), owner.end(), -1);
        return;
    }
    remaining_.resize(n);
    for (std::size_t i = 0; i < n; ++i) remaining_[i] = ctx.ues[i].queued_bytes * 8.0;
    for (int k = 0; k < ctx.grid->n_rbg(); ++k) {
        owner[static_cast<std::size_t>(k)] = -1;
        for (std::size_t tries = 0; tries < n; ++tries) {
            const std::size_t i = next_ % n;
            next_ = (next_ + 1) % n;
            const auto& ue = ctx.ues[i];
            if (remaining_[i] > 0 && ue.cqi[static_cast<std::size_t>(k)] > 0) {
                owner[static_cast<std::size_t>(k)] = static_cast<int32_t>(i);
                remaining_[i] -= ctx.grid->rbg_bits(k, ue.cqi[static_cast<std::size_t>(k)]);
                break;
            }
        }
    }
}

void GreedyMetricScheduler::schedule(const SlotContext& ctx, std::span<int32_t> owner) {
    const auto n = ctx.ues.size();
    granted_bits_.assign(n, 0.0);
    begin_slot(ctx);
    for (int k = 0; k < ctx.grid->n_rbg(); ++k) {
        const auto rk = static_cast<std::size_t>(k);
        int32_t best = -1;
        double best_metric = -1e300;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& ue = ctx.ues[i];
            const uint8_t cqi = ue.cqi[rk];
            if (cqi == 0 || granted_bits_[i] >= ue.queued_bytes * 8.0) continue;
            const double m = metric(ue, ctx.grid->rbg_bits(k, cqi));
            if (m > best_metric) {
                best_metric = m;
                best = static_cast<int32_t>(i);
            }
        }
        owner[rk] = best;
        if (best >= 0) {
            const auto b = static_cast<std::size_t>(best);
            granted_bits_[b] += ctx.grid->rbg_bits(k, ctx.ues[b].cqi[rk]);
        }
    }
}

double ProportionalFair::metric(const UeView& ue, double rate_bits) {
    return rate_bits / std::max(ue.avg_bits_per_tti, kMinAvgBits);
}

double MLWDF::metric(const UeView& ue, double rate_bits) {
    const double pf = rate_bits / std::max(ue.avg_bits_per_tti, kMinAvgBits);
    if (ue.deadline_tti <= 0) return pf;
    const double a = -std::log(delta_) / ue.deadline_tti;
    return a * std::max(ue.hol_delay_tti, 1) * pf;
}

std::unique_ptr<Scheduler> make_scheduler(const std::string& name) {
    if (name == "RR") return std::make_unique<RoundRobin>();
    if (name == "MaxCI") return std::make_unique<MaxCI>();
    if (name == "PF") return std::make_unique<ProportionalFair>();
    if (name == "M-LWDF") return std::make_unique<MLWDF>();
    throw std::invalid_argument("unknown scheduler: " + name);
}

}  // namespace sched
