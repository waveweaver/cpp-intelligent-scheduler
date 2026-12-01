// Per-TTI scheduling decision cost for each policy as the number of UEs grows.
// One iteration = one call to schedule() for a 50-PRB (17-RBG) cell.

#include <benchmark/benchmark.h>

#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "sched/learned.hpp"
#include "sched/scheduler.hpp"

using namespace sched;

namespace {

struct Cell {
    Grid grid;
    std::vector<std::vector<uint8_t>> cqi;
    std::vector<UeView> views;
    std::vector<int32_t> owner;
    explicit Cell(int n_ue) {
        std::mt19937_64 rng(42);
        std::uniform_int_distribution<int> c(1, 15), cls(0, 2), q(100, 50'000), hol(0, 4);
        for (int i = 0; i < n_ue; ++i) {
            std::vector<uint8_t> row(static_cast<std::size_t>(grid.n_rbg()));
            for (auto& v : row) v = static_cast<uint8_t>(c(rng));
            cqi.push_back(std::move(row));
        }
        for (int i = 0; i < n_ue; ++i) {
            const auto k = static_cast<TrafficClass>(cls(rng));
            views.push_back({k, cqi[static_cast<std::size_t>(i)], 2000.0 + i, q(rng), hol(rng),
                             k == TrafficClass::URLLC ? 5 : 0});
        }
        owner.resize(static_cast<std::size_t>(grid.n_rbg()));
    }
};

Mlp bench_model() {
    std::ifstream f("results/model.txt");
    if (f) return Mlp::load(f);
    Mlp m(kLearnedFeatures, 16);  // random weights: same cost as a trained model
    std::mt19937_64 rng(1);
    std::normal_distribution<float> z(0.0f, 0.5f);
    std::vector<float> p(m.n_params());
    for (auto& v : p) v = z(rng);
    m.set_params(p);
    return m;
}

void run(benchmark::State& state, std::unique_ptr<Scheduler> s) {
    Cell cell(static_cast<int>(state.range(0)));
    int64_t t = 0;
    for (auto _ : state) {
        s->schedule({t++, &cell.grid, cell.views}, cell.owner);
        benchmark::DoNotOptimize(cell.owner.data());
    }
    state.counters["ues"] = static_cast<double>(state.range(0));
}

void BM_RR(benchmark::State& s) { run(s, make_scheduler("RR")); }
void BM_PF(benchmark::State& s) { run(s, make_scheduler("PF")); }
void BM_MLWDF(benchmark::State& s) { run(s, make_scheduler("M-LWDF")); }
void BM_LearnedFp32(benchmark::State& s) {
    run(s, std::make_unique<LearnedScheduler>(bench_model(), InferenceMode::Fp32));
}
void BM_LearnedFp32Fused(benchmark::State& s) {
    run(s, std::make_unique<LearnedScheduler>(bench_model(), InferenceMode::Fp32Fused));
}
void BM_LearnedInt8(benchmark::State& s) {
    run(s, std::make_unique<LearnedScheduler>(bench_model(), InferenceMode::Int8));
}

}  // namespace

BENCHMARK(BM_RR)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK(BM_PF)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK(BM_MLWDF)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK(BM_LearnedFp32)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK(BM_LearnedFp32Fused)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK(BM_LearnedInt8)->Arg(8)->Arg(32)->Arg(128);
BENCHMARK_MAIN();
