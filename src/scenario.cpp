#include "sched/scenario.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace sched {

TraceSet load_traces(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open traces: " + path);
    TraceSet ts;
    ts.source = path;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string id, split, cell;
        std::getline(ss, id, ',');
        std::getline(ss, split, ',');
        CqiTrace tr;
        while (std::getline(ss, cell, ',')) tr.cqi.push_back(std::stof(cell));
        if (tr.cqi.empty()) continue;
        (split == "test" ? ts.test : ts.train).push_back(std::move(tr));
    }
    if (ts.train.empty() || ts.test.empty())
        throw std::runtime_error("traces file needs both train and test traces: " + path);
    return ts;
}

TraceSet synthetic_traces(int n_train, int n_test, int length, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> mean_d(5.0, 12.0);
    std::normal_distribution<double> noise(0.0, 1.0);
    auto make = [&](int count) {
        std::vector<CqiTrace> v;
        for (int k = 0; k < count; ++k) {
            CqiTrace tr;
            const double m = mean_d(rng);
            double x = m;
            for (int i = 0; i < length; ++i) {
                x = m + 0.8 * (x - m) + 0.8 * noise(rng);
                tr.cqi.push_back(static_cast<float>(std::clamp(x, 1.0, 15.0)));
            }
            v.push_back(std::move(tr));
        }
        return v;
    };
    TraceSet ts;
    ts.train = make(n_train);
    ts.test = make(n_test);
    ts.source = "synthetic";
    return ts;
}

SimConfig make_scenario(const std::vector<CqiTrace>& pool, LoadLevel load, int64_t n_tti,
                        uint64_t seed) {
    SimConfig cfg;
    cfg.n_tti = n_tti;
    cfg.warmup_tti = std::min<int64_t>(1000, n_tti / 5);
    cfg.seed = seed;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, pool.size() - 1);
    std::uniform_int_distribution<int> offset(0, 1'000'000);
    auto trace = [&] {
        CqiTrace t = pool[pick(rng)];
        // Start each UE at a random point of its trace so UEs sharing a trace differ.
        std::rotate(t.cqi.begin(),
                    t.cqi.begin() + static_cast<std::ptrdiff_t>(
                                        static_cast<std::size_t>(offset(rng)) % t.cqi.size()),
                    t.cqi.end());
        return t;
    };
    for (int i = 0; i < load.n_embb; ++i)
        cfg.ues.push_back({{TrafficClass::eMBB, 4.0, 0.0, 1500, 0}, trace()});
    for (int i = 0; i < 4; ++i)
        cfg.ues.push_back({{TrafficClass::URLLC, 0.0, 500.0, 250, 5}, trace()});
    for (int i = 0; i < 6; ++i)
        cfg.ues.push_back({{TrafficClass::MTC, 0.0, 30.0, 125, 0}, trace()});
    return cfg;
}

double objective(const SimResult& r) {
    double u = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < r.ue_mbps.size(); ++i) {
        // eMBB UEs come first in make_scenario.
        if (n >= r.cls[0].n_ues) break;
        u += std::log(std::max(r.ue_mbps[i], 0.01));
        ++n;
    }
    if (n) u /= n;
    return u - 20.0 * r.cls[2].violation_rate() -
           std::max(0.0, r.cls[1].delay_p95_ms - 100.0) / 100.0;
}

}  // namespace sched
