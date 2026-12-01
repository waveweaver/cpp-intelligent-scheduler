#include "sched/traffic.hpp"

namespace sched {

Source::Source(TrafficSpec spec, uint64_t seed)
    : spec_(spec), rng_(seed), poisson_(spec.packets_per_s > 0 ? spec.packets_per_s / 1000.0 : 1.0) {}

int64_t Source::arrivals(int64_t tti, std::deque<Packet>& queue) {
    int64_t added = 0;
    const int bytes = spec_.packet_bytes;
    if (spec_.cls == TrafficClass::eMBB) {
        // Constant bitrate: accumulate credit each 1 ms TTI, emit whole packets.
        cbr_credit_bits_ += spec_.rate_mbps * 1e3;  // Mbps * 1 ms = kbit = 1e3 bits
        while (cbr_credit_bits_ >= bytes * 8.0) {
            cbr_credit_bits_ -= bytes * 8.0;
            queue.push_back({tti, bytes});
            added += bytes;
        }
    } else {
        for (int i = poisson_(rng_); i > 0; --i) {
            queue.push_back({tti, bytes});
            added += bytes;
        }
    }
    return added;
}

}  // namespace sched
