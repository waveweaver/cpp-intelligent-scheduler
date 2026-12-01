// Run every scheduler on held-out test traces across load levels and seeds; write a CSV.
//
// Usage: sched_eval [--traces FILE] [--model model.txt] [--out results.csv]
//                   [--seeds 5] [--tti 10000] [--loads 1,2,4,6,8]

#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "sched/learned.hpp"
#include "sched/scenario.hpp"

using namespace sched;

int main(int argc, char** argv) try {
    std::string traces_path, model_path, out = "results.csv", loads_s = "1,2,4,6,8";
    int seeds = 5;
    int64_t tti = 10'000;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--traces") traces_path = v;
        else if (k == "--model") model_path = v;
        else if (k == "--out") out = v;
        else if (k == "--seeds") seeds = std::stoi(v);
        else if (k == "--tti") tti = std::stoll(v);
        else if (k == "--loads") loads_s = v;
        else throw std::invalid_argument("unknown flag " + k);
    }
    const TraceSet traces = traces_path.empty() ? synthetic_traces(64, 32, 2000, 7)
                                                : load_traces(traces_path);
    std::vector<int> loads;
    {
        std::stringstream ss(loads_s);
        std::string x;
        while (std::getline(ss, x, ',')) loads.push_back(std::stoi(x));
    }
    Mlp model;
    if (!model_path.empty()) {
        std::ifstream f(model_path);
        model = Mlp::load(f);
    }

    std::ofstream csv(out);
    csv << "traces,scheduler,n_embb,seed,objective,cell_mbps,rbg_utilisation,"
           "embb_mean_mbps,embb_jain,embb_offered_mbps,embb_delay_p95_ms,"
           "urllc_violation_rate,urllc_delay_p95_ms,mtc_delay_p95_ms,"
           "decision_ns_mean,decision_ns_p99,state_bytes\n";
    for (int load : loads) {
        for (int s = 1; s <= seeds; ++s) {
            // Test seeds are disjoint from the trainer's (which use seed * 1000 + ...).
            const auto cfg = make_scenario(traces.test, {load}, tti, 900'000 + s);
            std::vector<std::unique_ptr<Scheduler>> scheds;
            for (const char* n : {"RR", "MaxCI", "PF", "M-LWDF"}) scheds.push_back(make_scheduler(n));
            if (model.n_in() > 0) {
                scheds.push_back(std::make_unique<LearnedScheduler>(model, InferenceMode::Fp32));
                scheds.push_back(std::make_unique<LearnedScheduler>(model, InferenceMode::Fp32Fused));
                scheds.push_back(std::make_unique<LearnedScheduler>(model, InferenceMode::Int8));
            }
            for (auto& sc : scheds) {
                const SimResult r = simulate(cfg, *sc);
                csv << traces.source << ',' << r.scheduler << ',' << load << ',' << s << ','
                    << objective(r) << ',' << r.cell_mbps << ',' << r.rbg_utilisation << ','
                    << r.cls[0].mean_ue_mbps << ',' << r.cls[0].jain << ','
                    << r.cls[0].offered_mbps << ',' << r.cls[0].delay_p95_ms << ','
                    << r.cls[2].violation_rate() << ',' << r.cls[2].delay_p95_ms << ','
                    << r.cls[1].delay_p95_ms << ',' << r.decision_ns_mean << ','
                    << r.decision_ns_p99 << ',' << r.scheduler_state_bytes << '\n';
            }
            std::cout << "load " << load << " seed " << s << " done\n";
        }
    }
    std::cout << "wrote " << out << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
