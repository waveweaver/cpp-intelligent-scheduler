// Experiment scenarios, CQI trace loading and the policy objective.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sched/simulator.hpp"

namespace sched {

struct TraceSet {
    std::vector<CqiTrace> train, test;
    std::string source;  // file path, or "synthetic"
};

// CSV: one trace per line: id,split,cqi_0,cqi_1,...   (split = train | test)
TraceSet load_traces(const std::string& path);
// AR(1) CQI traces around per-trace means drawn from [5, 12]; used by tests and CI, and as a
// fallback when the ColO-RAN traces are not available.
TraceSet synthetic_traces(int n_train, int n_test, int length, uint64_t seed);

// Traffic mix per cell: n_embb eMBB UEs (4 Mbps CBR, 1500 B), 4 URLLC UEs (Poisson 500 pkt/s
// of 250 B = 1 Mbps, 5 ms deadline) and 6 MTC UEs (Poisson 30 pkt/s of 125 B).
struct LoadLevel {
    int n_embb;
};

SimConfig make_scenario(const std::vector<CqiTrace>& pool, LoadLevel load, int64_t n_tti,
                        uint64_t seed);

// Objective used to train the learned policy and reported for every scheduler:
//   J = mean over eMBB UEs of ln(throughput Mbps)          (proportional-fair utility)
//       - 20 * URLLC deadline-violation rate
//       - max(0, MTC p95 delay - 100 ms) / 100 ms
double objective(const SimResult& r);

}  // namespace sched
