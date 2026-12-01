#include <gtest/gtest.h>

#include <vector>

#include "sched/scheduler.hpp"

using namespace sched;

namespace {

struct Fixture {
    Grid grid;
    std::vector<std::vector<uint8_t>> cqi;
    std::vector<UeView> views;
    std::vector<int32_t> owner;

    explicit Fixture(std::vector<uint8_t> wideband) {
        for (auto c : wideband) cqi.emplace_back(static_cast<std::size_t>(grid.n_rbg()), c);
        for (auto& c : cqi)
            views.push_back({TrafficClass::eMBB, c, 1000.0, 1'000'000, 1, 0});
        owner.resize(static_cast<std::size_t>(grid.n_rbg()));
    }
    std::vector<int> count(Scheduler& s, int ttis) {
        std::vector<int> n(views.size(), 0);
        for (int t = 0; t < ttis; ++t) {
            s.schedule({t, &grid, views}, owner);
            for (auto o : owner)
                if (o >= 0) ++n[static_cast<std::size_t>(o)];
        }
        return n;
    }
};

}  // namespace

TEST(Schedulers, RoundRobinSplitsRbgsEvenly) {
    Fixture f({5, 10, 15});
    RoundRobin rr;
    auto n = f.count(rr, 300);
    EXPECT_NEAR(n[0], n[1], 2);
    EXPECT_NEAR(n[1], n[2], 2);
}

TEST(Schedulers, MaxCiAlwaysPicksBestChannel) {
    Fixture f({5, 10, 15});
    MaxCI m;
    auto n = f.count(m, 10);
    EXPECT_EQ(n[0], 0);
    EXPECT_EQ(n[1], 0);
    EXPECT_EQ(n[2], 10 * f.grid.n_rbg());
}

TEST(Schedulers, ProportionalFairEqualisesTimeShareUnderStaticChannels) {
    // With static channels and the PF average updated from service, PF converges to equal
    // time shares. Emulate the simulator's EWMA update here.
    Fixture f({4, 12});
    ProportionalFair pf;
    std::vector<double> share(2, 0.0);
    for (int t = 0; t < 4000; ++t) {
        pf.schedule({t, &f.grid, f.views}, f.owner);
        std::vector<double> bits(2, 0.0);
        for (int k = 0; k < f.grid.n_rbg(); ++k) {
            const auto o = f.owner[static_cast<std::size_t>(k)];
            if (o < 0) continue;
            bits[static_cast<std::size_t>(o)] += f.grid.rbg_bits(k, f.cqi[static_cast<std::size_t>(o)][0]);
            if (t >= 1000) share[static_cast<std::size_t>(o)] += 1;
        }
        for (int i = 0; i < 2; ++i) {
            auto& v = f.views[static_cast<std::size_t>(i)];
            v.avg_bits_per_tti = 0.99 * v.avg_bits_per_tti + 0.01 * bits[static_cast<std::size_t>(i)];
        }
    }
    EXPECT_NEAR(share[0] / (share[0] + share[1]), 0.5, 0.05);
}

TEST(Schedulers, MlwdfPrioritisesUrgentDeadlineTraffic) {
    Fixture f({12, 6});
    f.views[1].cls = TrafficClass::URLLC;
    f.views[1].deadline_tti = 5;
    f.views[1].hol_delay_tti = 4;
    f.views[1].queued_bytes = 50;  // 400 bits: one RBG at CQI 6 carries ~444 bits
    MLWDF m;
    m.schedule({0, &f.grid, f.views}, f.owner);
    EXPECT_EQ(f.owner[0], 1);  // urgent URLLC UE wins the first RBG despite a worse channel
    EXPECT_EQ(f.owner[1], 0);  // its queue is covered, the rest go to the eMBB UE
}

TEST(Schedulers, GreedyDoesNotOverGrantSmallQueues) {
    Fixture f({15, 15});
    f.views[0].queued_bytes = 10;  // one RBG is plenty
    ProportionalFair pf;
    pf.schedule({0, &f.grid, f.views}, f.owner);
    int to0 = 0;
    for (auto o : f.owner) to0 += o == 0;
    EXPECT_EQ(to0, 1);
}

TEST(Schedulers, EmptyCellLeavesRbgsUnassigned) {
    Grid g;
    std::vector<UeView> none;
    std::vector<int32_t> owner(static_cast<std::size_t>(g.n_rbg()), 7);
    RoundRobin rr;
    rr.schedule({0, &g, none}, owner);
    for (auto o : owner) EXPECT_EQ(o, -1);
}
