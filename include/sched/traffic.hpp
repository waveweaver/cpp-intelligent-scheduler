// Traffic sources and per-UE downlink queues.
#pragma once

#include <cstdint>
#include <deque>
#include <random>

namespace sched {

enum class TrafficClass : uint8_t { eMBB = 0, MTC = 1, URLLC = 2 };

struct TrafficSpec {
    TrafficClass cls = TrafficClass::eMBB;
    double rate_mbps = 0.0;        // eMBB: constant bitrate
    double packets_per_s = 0.0;    // MTC/URLLC: Poisson arrivals
    int packet_bytes = 1500;
    int deadline_tti = 0;          // 0 = no deadline; URLLC packets older than this are dropped
};

struct Packet {
    int64_t arrival_tti;
    int32_t remaining_bytes;
};

// Generates arrivals for one UE, one TTI at a time.
class Source {
public:
    Source(TrafficSpec spec, uint64_t seed);
    // Append packets arriving during `tti` to `queue`; returns bytes added.
    int64_t arrivals(int64_t tti, std::deque<Packet>& queue);
    [[nodiscard]] const TrafficSpec& spec() const { return spec_; }

private:
    TrafficSpec spec_;
    std::mt19937_64 rng_;
    std::poisson_distribution<int> poisson_;
    double cbr_credit_bits_ = 0.0;
};

}  // namespace sched
