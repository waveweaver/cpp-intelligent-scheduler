#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <sstream>

#include "sched/learned.hpp"
#include "sched/mlp.hpp"

using namespace sched;

namespace {
Mlp random_mlp(int n_in, int n_hidden, uint64_t seed) {
    Mlp m(n_in, n_hidden);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> z(0.0f, 0.5f);
    std::vector<float> p(m.n_params());
    for (auto& v : p) v = z(rng);
    m.set_params(p);
    return m;
}
}  // namespace

TEST(Mlp, ForwardMatchesHandComputation) {
    Mlp m(2, 2);
    // w1 = [[1, 2], [-1, 1]], b1 = [0, 0.5], w2 = [3, -2], b2 = 1
    m.set_params(std::vector<float>{1, 2, -1, 1, 0, 0.5f, 3, -2, 1});
    // x = [1, 1]: h = relu([3, 0.5]) -> out = 3*3 - 2*0.5 + 1 = 9
    EXPECT_FLOAT_EQ(m.forward(std::vector<float>{1, 1}), 9.0f);
    // x = [2, -1]: h = relu([0, -2.5]) = [0, 0] -> out = 1
    EXPECT_FLOAT_EQ(m.forward(std::vector<float>{2, -1}), 1.0f);
}

TEST(Mlp, Int8StaysCloseToFloat) {
    auto m = random_mlp(kLearnedFeatures, 16, 3);
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<float> u(0.0f, 3.0f);
    double max_rel = 0, sum_rel = 0;
    for (int t = 0; t < 1000; ++t) {
        std::vector<float> x(kLearnedFeatures);
        for (auto& v : x) v = u(rng);
        const float a = m.forward(x), b = m.forward_int8(x);
        const double rel = std::abs(a - b) / (std::abs(a) + 1.0);
        max_rel = std::max(max_rel, rel);
        sum_rel += rel;
    }
    EXPECT_LT(sum_rel / 1000.0, 0.02);
    EXPECT_LT(max_rel, 0.08);
}

TEST(Mlp, Int8UsuallyPicksTheSameCandidate) {
    // What matters for scheduling is the argmax over candidate UEs, not the raw score.
    auto m = random_mlp(kLearnedFeatures, 16, 4);
    std::mt19937_64 rng(6);
    std::uniform_real_distribution<float> u(0.0f, 3.0f);
    int agree = 0;
    for (int t = 0; t < 500; ++t) {
        int best_f = 0, best_q = 0;
        float sf = -1e30f, sq = -1e30f;
        for (int c = 0; c < 16; ++c) {
            std::vector<float> x(kLearnedFeatures);
            for (auto& v : x) v = u(rng);
            const float a = m.forward(x), b = m.forward_int8(x);
            if (a > sf) { sf = a; best_f = c; }
            if (b > sq) { sq = b; best_q = c; }
        }
        agree += best_f == best_q;
    }
    EXPECT_GT(agree, 450);  // > 90% identical decisions
}

TEST(Mlp, SaveLoadRoundTrip) {
    auto m = random_mlp(kLearnedFeatures, 16, 9);
    std::stringstream ss;
    m.save(ss);
    auto back = Mlp::load(ss);
    std::vector<float> x(kLearnedFeatures, 0.7f);
    EXPECT_FLOAT_EQ(m.forward(x), back.forward(x));
    EXPECT_LT(back.int8_bytes(), back.float_bytes());
}

TEST(Mlp, RejectsWrongParameterCount) {
    Mlp m(3, 4);
    EXPECT_THROW(m.set_params(std::vector<float>(5)), std::invalid_argument);
}

TEST(Learned, FusedEvaluationMatchesPlainForwardPass) {
    auto m = random_mlp(kLearnedFeatures, 16, 21);
    Grid g;
    std::vector<std::vector<uint8_t>> cqi;
    std::vector<UeView> views;
    std::mt19937_64 rng(2);
    std::uniform_int_distribution<int> c(1, 15);
    for (int i = 0; i < 6; ++i) {
        std::vector<uint8_t> row(static_cast<std::size_t>(g.n_rbg()));
        for (auto& v : row) v = static_cast<uint8_t>(c(rng));
        cqi.push_back(std::move(row));
    }
    for (int i = 0; i < 6; ++i)
        views.push_back({static_cast<TrafficClass>(i % 3), cqi[static_cast<std::size_t>(i)],
                         500.0 * (i + 1), 2000 * (i + 1), i, i % 3 == 2 ? 5 : 0});
    std::vector<int32_t> a(static_cast<std::size_t>(g.n_rbg())), b(a.size());
    LearnedScheduler plain(m, InferenceMode::Fp32), fused(m, InferenceMode::Fp32Fused);
    plain.schedule({0, &g, views}, a);
    fused.schedule({0, &g, views}, b);
    EXPECT_EQ(a, b);
}
