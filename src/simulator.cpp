#include "sched/simulator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <numeric>
#include <random>

namespace sched {

namespace {

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const auto k = static_cast<std::size_t>(std::ceil(q * static_cast<double>(v.size())) - 1);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    return v[k];
}

double jain(const std::vector<double>& x) {
    double s = 0, s2 = 0;
    for (double v : x) {
        s += v;
        s2 += v * v;
    }
    return s2 > 0 ? s * s / (static_cast<double>(x.size()) * s2) : 0.0;
}

struct UeRuntime {
    Source source;
    Channel channel;
    std::deque<Packet> queue;
    int64_t queued_bytes = 0;
    double avg_bits = 0;
    int64_t delivered_bytes = 0;  // after warm-up
};

}  // namespace

SimResult simulate(const SimConfig& cfg, Scheduler& scheduler) {
    const Grid& grid = cfg.grid;
    const int n_rbg = grid.n_rbg();
    const auto n = cfg.ues.size();
    std::vector<UeRuntime> ues;
    ues.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const uint64_t s = cfg.seed * 1'000'003ULL + i * 7919ULL;
        ues.push_back({Source(cfg.ues[i].traffic, s + 1),
                       Channel(cfg.ues[i].trace, n_rbg, cfg.fading_sigma_db, cfg.fading_rho, s + 2),
                       {}, 0, 0.0, 0});
    }
    std::mt19937_64 harq_rng(cfg.seed ^ 0x9E3779B97F4A7C15ULL);
    std::bernoulli_distribution tb_error(cfg.bler);

    std::vector<UeView> views(n);
    std::vector<int32_t> owner(static_cast<std::size_t>(n_rbg));
    std::vector<double> tti_bits(n);
    std::vector<double> decision_ns;
    decision_ns.reserve(static_cast<std::size_t>(cfg.n_tti));
    std::vector<double> delays[3];
    int64_t delivered[3] = {0, 0, 0}, dropped[3] = {0, 0, 0};
    int64_t assigned_rbgs = 0;
    const double alpha = 1.0 / cfg.pf_time_constant;

    for (int64_t t = 0; t < cfg.n_tti; ++t) {
        const bool measuring = t >= cfg.warmup_tti;
        for (std::size_t i = 0; i < n; ++i) {
            auto& u = ues[i];
            u.channel.step(t);
            u.queued_bytes += u.source.arrivals(t, u.queue);
            // Deadline flows: drop packets that can no longer arrive in time.
            const int dl = u.source.spec().deadline_tti;
            while (dl > 0 && !u.queue.empty() && t - u.queue.front().arrival_tti >= dl) {
                u.queued_bytes -= u.queue.front().remaining_bytes;
                if (u.queue.front().arrival_tti >= cfg.warmup_tti)
                    ++dropped[static_cast<int>(u.source.spec().cls)];
                u.queue.pop_front();
            }
            views[i] = {u.source.spec().cls,
                        u.channel.cqi(),
                        u.avg_bits,
                        u.queued_bytes,
                        u.queue.empty() ? 0 : static_cast<int32_t>(t - u.queue.front().arrival_tti),
                        dl};
        }

        SlotContext ctx{t, &grid, views};
        const auto t0 = std::chrono::steady_clock::now();
        scheduler.schedule(ctx, owner);
        const auto t1 = std::chrono::steady_clock::now();
        if (measuring)
            decision_ns.push_back(
                std::chrono::duration<double, std::nano>(t1 - t0).count());

        std::fill(tti_bits.begin(), tti_bits.end(), 0.0);
        for (int k = 0; k < n_rbg; ++k) {
            const int32_t o = owner[static_cast<std::size_t>(k)];
            if (o < 0) continue;
            const auto oi = static_cast<std::size_t>(o);
            tti_bits[oi] += grid.rbg_bits(k, ues[oi].channel.cqi()[static_cast<std::size_t>(k)]);
            if (measuring) ++assigned_rbgs;
        }

        for (std::size_t i = 0; i < n; ++i) {
            auto& u = ues[i];
            double served_bits = 0;
            // One transport block per UE per TTI; on error nothing is delivered and the data
            // stays queued for a later TTI (HARQ retransmission folded into rescheduling).
            if (tti_bits[i] > 0 && !tb_error(harq_rng)) {
                auto budget = static_cast<int64_t>(tti_bits[i] / 8.0);
                while (budget > 0 && !u.queue.empty()) {
                    auto& p = u.queue.front();
                    const auto take = std::min<int64_t>(budget, p.remaining_bytes);
                    p.remaining_bytes -= static_cast<int32_t>(take);
                    budget -= take;
                    u.queued_bytes -= take;
                    served_bits += static_cast<double>(take) * 8.0;
                    if (measuring) u.delivered_bytes += take;
                    if (p.remaining_bytes == 0) {
                        if (p.arrival_tti >= cfg.warmup_tti) {
                            const int c = static_cast<int>(u.source.spec().cls);
                            ++delivered[c];
                            delays[c].push_back(static_cast<double>(t - p.arrival_tti + 1));
                        }
                        u.queue.pop_front();
                    }
                }
            }
            u.avg_bits = (1.0 - alpha) * u.avg_bits + alpha * served_bits;
        }
    }

    SimResult r;
    r.scheduler = std::string(scheduler.name());
    const double seconds = static_cast<double>(cfg.n_tti - cfg.warmup_tti) / 1000.0;
    std::vector<double> per_class[3];
    double total_bytes = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double mbps = static_cast<double>(ues[i].delivered_bytes) * 8.0 / seconds / 1e6;
        r.ue_mbps.push_back(mbps);
        total_bytes += static_cast<double>(ues[i].delivered_bytes);
        const auto& spec = cfg.ues[i].traffic;
        const int c = static_cast<int>(spec.cls);
        per_class[c].push_back(mbps);
        r.cls[c].offered_mbps += spec.cls == TrafficClass::eMBB
                                     ? spec.rate_mbps
                                     : spec.packets_per_s * spec.packet_bytes * 8.0 / 1e6;
    }
    for (int c = 0; c < 3; ++c) {
        auto& cs = r.cls[c];
        cs.n_ues = static_cast<int>(per_class[c].size());
        if (cs.n_ues) {
            cs.mean_ue_mbps = std::accumulate(per_class[c].begin(), per_class[c].end(), 0.0) /
                              cs.n_ues;
            cs.jain = jain(per_class[c]);
            cs.offered_mbps /= cs.n_ues;
        }
        cs.delay_p50_ms = percentile(delays[c], 0.50);
        cs.delay_p95_ms = percentile(delays[c], 0.95);
        cs.delivered_packets = delivered[c];
        cs.dropped_packets = dropped[c];
    }
    r.cell_mbps = total_bytes * 8.0 / seconds / 1e6;
    r.rbg_utilisation = static_cast<double>(assigned_rbgs) /
                        (static_cast<double>(n_rbg) * static_cast<double>(cfg.n_tti - cfg.warmup_tti));
    r.decision_ns_mean = decision_ns.empty()
                             ? 0.0
                             : std::accumulate(decision_ns.begin(), decision_ns.end(), 0.0) /
                                   static_cast<double>(decision_ns.size());
    r.decision_ns_p99 = percentile(decision_ns, 0.99);
    r.scheduler_state_bytes = scheduler.state_bytes();
    return r;
}

}  // namespace sched
