#include <gtest/gtest.h>

#include "sched/scenario.hpp"
#include "sched/simulator.hpp"

using namespace sched;

namespace {
SimConfig light_cell() {
    SimConfig cfg;
    cfg.n_tti = 5000;
    cfg.warmup_tti = 1000;
    CqiTrace good{{12.0f}, 250};
    cfg.ues.push_back({{TrafficClass::eMBB, 2.0, 0.0, 1500, 0}, good});
    cfg.ues.push_back({{TrafficClass::URLLC, 0.0, 200.0, 250, 5}, good});
    cfg.ues.push_back({{TrafficClass::MTC, 0.0, 30.0, 125, 0}, good});
    return cfg;
}
}  // namespace

TEST(Simulator, LightLoadIsServedInFull) {
    auto cfg = light_cell();
    auto pf = make_scheduler("PF");
    auto r = simulate(cfg, *pf);
    EXPECT_NEAR(r.cls[0].mean_ue_mbps, 2.0, 0.1);   // eMBB gets its full 2 Mbps
    EXPECT_EQ(r.cls[2].dropped_packets, 0);         // no URLLC deadline misses
    EXPECT_GT(r.cls[2].delivered_packets, 600);
    EXPECT_LT(r.rbg_utilisation, 0.5);
}

TEST(Simulator, NeverDeliversMoreThanOffered) {
    auto cfg = make_scenario(synthetic_traces(8, 8, 200, 1).test, {8}, 4000, 3);
    auto mc = make_scheduler("MaxCI");
    auto r = simulate(cfg, *mc);
    for (int c = 0; c < 3; ++c) EXPECT_LE(r.cls[c].mean_ue_mbps, r.cls[c].offered_mbps * 1.05);
    EXPECT_LE(r.rbg_utilisation, 1.0);
}

TEST(Simulator, IsDeterministicForASeed) {
    auto cfg = make_scenario(synthetic_traces(8, 8, 200, 1).test, {4}, 3000, 11);
    auto a = make_scheduler("M-LWDF");
    auto b = make_scheduler("M-LWDF");
    auto ra = simulate(cfg, *a), rb = simulate(cfg, *b);
    EXPECT_EQ(ra.ue_mbps, rb.ue_mbps);
    EXPECT_EQ(ra.cls[2].dropped_packets, rb.cls[2].dropped_packets);
}

TEST(Simulator, OverloadedMaxCiStarvesSomeoneButPfDoesNot) {
    auto cfg = make_scenario(synthetic_traces(16, 16, 400, 2).test, {8}, 6000, 5);
    auto mc = make_scheduler("MaxCI");
    auto pf = make_scheduler("PF");
    auto rm = simulate(cfg, *mc), rp = simulate(cfg, *pf);
    EXPECT_GT(rp.cls[0].jain, rm.cls[0].jain);
}

TEST(Objective, PenalisesUrllcViolations) {
    SimResult r;
    r.cls[0].n_ues = 1;
    r.ue_mbps = {1.0};  // ln(1) = 0
    EXPECT_DOUBLE_EQ(objective(r), 0.0);
    r.cls[2].delivered_packets = 90;
    r.cls[2].dropped_packets = 10;
    EXPECT_DOUBLE_EQ(objective(r), -2.0);
}
