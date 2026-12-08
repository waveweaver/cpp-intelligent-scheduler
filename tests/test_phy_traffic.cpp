#include <gtest/gtest.h>

#include <deque>

#include "sched/phy.hpp"
#include "sched/traffic.hpp"

using namespace sched;

TEST(Phy, CqiEfficiencyIsStrictlyIncreasing) {
    for (std::size_t i = 1; i < kCqiEfficiency.size(); ++i)
        EXPECT_GT(kCqiEfficiency[i], kCqiEfficiency[i - 1]);
    EXPECT_DOUBLE_EQ(kCqiEfficiency[15], 5.5547);
}

TEST(Phy, GridHas17RbgsAndShortLastRbg) {
    Grid g;
    EXPECT_EQ(g.n_rbg(), 17);
    EXPECT_EQ(g.prbs_in_rbg(0), 3);
    EXPECT_EQ(g.prbs_in_rbg(16), 2);  // 50 = 16 * 3 + 2, as in the ColO-RAN data
}

TEST(Phy, PeakRateIsPlausibleFor10MHzSiso) {
    Grid g;
    double bits = 0;
    for (int k = 0; k < g.n_rbg(); ++k) bits += g.rbg_bits(k, 15);
    const double mbps = bits / 1e3;  // bits per 1 ms TTI -> Mbps
    EXPECT_GT(mbps, 30.0);  // LTE 10 MHz SISO peak is ~37 Mbps
    EXPECT_LT(mbps, 40.0);
}

TEST(Phy, ChannelWithoutFadingFollowsTrace) {
    CqiTrace tr{{3.0f, 9.0f}, 10};
    Channel ch(tr, 17, 0.0, 0.0, 1);
    ch.step(0);
    for (auto c : ch.cqi()) EXPECT_EQ(c, 3);
    ch.step(10);
    for (auto c : ch.cqi()) EXPECT_EQ(c, 9);
}

TEST(Phy, ChannelRejectsEmptyTrace) {
    EXPECT_THROW(Channel(CqiTrace{{}, 250}, 17, 0.0, 0.0, 1), std::invalid_argument);
    EXPECT_THROW(Channel(CqiTrace{{5.0f}, 0}, 17, 0.0, 0.0, 1), std::invalid_argument);
}

TEST(Traffic, CbrDeliversExactRateOverOneSecond) {
    Source s({TrafficClass::eMBB, 4.0, 0.0, 1500, 0}, 1);
    std::deque<Packet> q;
    int64_t bytes = 0;
    for (int t = 0; t < 1000; ++t) bytes += s.arrivals(t, q);
    EXPECT_NEAR(bytes * 8.0 / 1e6, 4.0, 0.012);  // within one 1500 B packet
}

TEST(Traffic, PoissonMeanMatchesRate) {
    Source s({TrafficClass::URLLC, 0.0, 500.0, 250, 5}, 3);
    std::deque<Packet> q;
    for (int t = 0; t < 20'000; ++t) s.arrivals(t, q);
    EXPECT_NEAR(static_cast<double>(q.size()) / 20.0, 500.0, 15.0);  // 3 sigma ~ 15
}
