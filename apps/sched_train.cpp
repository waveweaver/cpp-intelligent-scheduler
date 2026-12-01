// Train the learned scheduling policy with the cross-entropy method (CEM).
//
// CEM is a black-box policy search: sample parameter vectors from a Gaussian, run each in
// the simulator, refit the Gaussian to the best ("elite") samples, repeat. It needs no
// gradients, so the simulator can stay plain C++. Candidates are evaluated in parallel.
//
// Usage: sched_train [--traces FILE] [--out model.txt] [--iters 30] [--pop 24] [--seed 1]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "sched/learned.hpp"
#include "sched/scenario.hpp"

using namespace sched;

namespace {

struct Args {
    std::string traces, out = "model.txt", log = "train_log.csv";
    int iters = 30, pop = 24, elite = 6, hidden = 16, episodes = 3, threads = 0;
    int64_t tti = 3000;
    uint64_t seed = 1;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--traces") a.traces = v;
        else if (k == "--out") a.out = v;
        else if (k == "--log") a.log = v;
        else if (k == "--iters") a.iters = std::stoi(v);
        else if (k == "--pop") a.pop = std::stoi(v);
        else if (k == "--elite") a.elite = std::stoi(v);
        else if (k == "--hidden") a.hidden = std::stoi(v);
        else if (k == "--episodes") a.episodes = std::stoi(v);
        else if (k == "--tti") a.tti = std::stoll(v);
        else if (k == "--threads") a.threads = std::stoi(v);
        else if (k == "--seed") a.seed = std::stoull(v);
        else throw std::invalid_argument("unknown flag " + k);
    }
    return a;
}

}  // namespace

int main(int argc, char** argv) try {
    const Args a = parse(argc, argv);
    const TraceSet traces = a.traces.empty() ? synthetic_traces(64, 32, 2000, 7)
                                             : load_traces(a.traces);
    std::cout << "traces: " << traces.source << " (" << traces.train.size() << " train)\n";
    const int threads = a.threads > 0 ? a.threads
                                      : std::max(1u, std::thread::hardware_concurrency());

    Mlp proto(kLearnedFeatures, a.hidden);
    const auto dim = proto.n_params();
    std::vector<double> mean(dim, 0.0), sd(dim, 0.5);
    std::mt19937_64 rng(a.seed);
    std::normal_distribution<double> z(0.0, 1.0);
    // Load levels used for training; evaluation adds levels the policy never saw.
    const LoadLevel levels[] = {{2}, {4}, {6}};

    std::ofstream log(a.log);
    log << "iter,best,elite_mean,population_mean,mean_sd\n";
    std::vector<float> best_params;
    double best_score = -1e300;

    for (int it = 0; it < a.iters; ++it) {
        std::vector<std::vector<float>> cand(static_cast<std::size_t>(a.pop),
                                             std::vector<float>(dim));
        for (auto& c : cand)
            for (std::size_t j = 0; j < dim; ++j)
                c[j] = static_cast<float>(mean[j] + sd[j] * z(rng));
        // Common random numbers: every candidate sees the same episodes this iteration.
        std::vector<SimConfig> eps;
        for (int e = 0; e < a.episodes; ++e)
            eps.push_back(make_scenario(traces.train, levels[e % 3], a.tti,
                                        a.seed * 1000 + static_cast<uint64_t>(it * 31 + e)));
        std::vector<double> score(static_cast<std::size_t>(a.pop), 0.0);
        std::vector<std::thread> pool;
        for (int w = 0; w < threads; ++w) {
            pool.emplace_back([&, w] {
                for (int c = w; c < a.pop; c += threads) {
                    Mlp m(kLearnedFeatures, a.hidden);
                    m.set_params(cand[static_cast<std::size_t>(c)]);
                    LearnedScheduler s(m, InferenceMode::Fp32Fused);
                    double sum = 0;
                    for (const auto& cfg : eps) sum += objective(simulate(cfg, s));
                    score[static_cast<std::size_t>(c)] = sum / static_cast<double>(eps.size());
                }
            });
        }
        for (auto& t : pool) t.join();

        std::vector<int> order(static_cast<std::size_t>(a.pop));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            return score[static_cast<std::size_t>(x)] > score[static_cast<std::size_t>(y)];
        });
        const auto top = static_cast<std::size_t>(order[0]);
        if (score[top] > best_score) {
            best_score = score[top];
            best_params = cand[top];
        }
        double elite_mean = 0;
        for (std::size_t j = 0; j < dim; ++j) {
            double m = 0, v = 0;
            for (int e = 0; e < a.elite; ++e) m += cand[static_cast<std::size_t>(order[e])][j];
            m /= a.elite;
            for (int e = 0; e < a.elite; ++e) {
                const double d = cand[static_cast<std::size_t>(order[e])][j] - m;
                v += d * d;
            }
            mean[j] = m;
            sd[j] = std::sqrt(v / a.elite) + 0.02;  // noise floor keeps exploring
        }
        for (int e = 0; e < a.elite; ++e) elite_mean += score[static_cast<std::size_t>(order[e])];
        elite_mean /= a.elite;
        const double pop_mean = std::accumulate(score.begin(), score.end(), 0.0) / a.pop;
        const double mean_sd = std::accumulate(sd.begin(), sd.end(), 0.0) / static_cast<double>(dim);
        log << it << ',' << score[top] << ',' << elite_mean << ',' << pop_mean << ',' << mean_sd
            << '\n';
        std::printf("iter %2d  best %.4f  elite %.4f  pop %.4f  sd %.3f\n", it, score[top],
                    elite_mean, pop_mean, mean_sd);
    }

    // Return the distribution mean (more robust than the single luckiest sample).
    Mlp out(kLearnedFeatures, a.hidden);
    std::vector<float> mp(dim);
    std::transform(mean.begin(), mean.end(), mp.begin(),
                   [](double v) { return static_cast<float>(v); });
    out.set_params(mp);
    std::ofstream f(a.out);
    out.save(f);
    std::cout << "saved " << a.out << " (" << dim << " parameters)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
}
