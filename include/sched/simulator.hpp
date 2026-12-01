// Single-cell downlink simulator with 1 ms TTIs.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sched/phy.hpp"
#include "sched/scheduler.hpp"
#include "sched/traffic.hpp"

namespace sched {

struct UeConfig {
    TrafficSpec traffic;
    CqiTrace trace;
};

struct SimConfig {
    Grid grid{};
    std::vector<UeConfig> ues;
    int64_t n_tti = 10'000;      // 10 s
    int64_t warmup_tti = 1'000;  // statistics start after 1 s
    double fading_sigma_db = 3.0;
    double fading_rho = 0.9;
    double bler = 0.1;            // transport-block error rate (link adaptation target)
    double pf_time_constant = 100.0;
    uint64_t seed = 1;
};

struct ClassStats {
    int n_ues = 0;
    double mean_ue_mbps = 0, jain = 0, offered_mbps = 0;
    double delay_p50_ms = 0, delay_p95_ms = 0;
    int64_t delivered_packets = 0, dropped_packets = 0;
    [[nodiscard]] double violation_rate() const {
        const auto n = delivered_packets + dropped_packets;
        return n ? static_cast<double>(dropped_packets) / static_cast<double>(n) : 0.0;
    }
};

struct SimResult {
    std::string scheduler;
    ClassStats cls[3];
    double cell_mbps = 0;
    double rbg_utilisation = 0;     // share of RBGs assigned to a UE
    double decision_ns_mean = 0;    // scheduler wall time per TTI
    double decision_ns_p99 = 0;
    std::size_t scheduler_state_bytes = 0;
    std::vector<double> ue_mbps;    // per UE, in config order
};

SimResult simulate(const SimConfig& cfg, Scheduler& scheduler);

}  // namespace sched
