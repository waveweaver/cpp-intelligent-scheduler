// Physical-layer abstractions: CQI table, resource grid and per-UE channel.
#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace sched {

// 3GPP TS 36.213 Table 7.2.3-1 (4-bit CQI): spectral efficiency in bits per resource element.
// Index 0 means "out of range" (no transmission).
inline constexpr std::array<double, 16> kCqiEfficiency = {
    0.0,    0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766,
    1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547};

// LTE-like grid matching the ColO-RAN setup: 10 MHz, 50 PRBs in resource block groups of 3.
struct Grid {
    int n_prb = 50;
    int rbg_size = 3;
    // Data resource elements per PRB per 1 ms TTI: 12 subcarriers x 14 symbols minus ~25%
    // control and reference-signal overhead.
    int data_re_per_prb = 126;

    [[nodiscard]] int n_rbg() const { return (n_prb + rbg_size - 1) / rbg_size; }
    [[nodiscard]] int prbs_in_rbg(int rbg) const {
        int last = n_prb - rbg * rbg_size;
        return last < rbg_size ? last : rbg_size;
    }
    // Bits one RBG carries in one TTI at a given CQI.
    [[nodiscard]] double rbg_bits(int rbg, int cqi) const {
        return kCqiEfficiency[static_cast<std::size_t>(cqi)] * data_re_per_prb *
               prbs_in_rbg(rbg);
    }
};

// A CQI trace sampled every `period_tti` TTIs (ColO-RAN reports every 250 ms = 250 TTIs).
struct CqiTrace {
    std::vector<float> cqi;
    int period_tti = 250;
    // An empty trace or a non-positive period would make at() divide by zero, so a Channel
    // rejects both when it is built.
    void validate() const {
        if (cqi.empty()) throw std::invalid_argument("CqiTrace: trace has no samples");
        if (period_tti <= 0) throw std::invalid_argument("CqiTrace: period_tti must be positive");
    }
    [[nodiscard]] double at(int64_t tti) const {
        auto i = static_cast<std::size_t>(tti / period_tti) % cqi.size();
        return cqi[i];
    }
};

// Per-UE channel: the wideband CQI comes from a trace; frequency-selective fast fading is
// SYNTHETIC - an AR(1) Gaussian process in dB per RBG (sigma, correlation rho per TTI),
// mapped to CQI steps at ~2 dB per step. The traces have one wideband value per 250 ms, so
// this is the part of the channel the data cannot provide.
class Channel {
public:
    Channel(CqiTrace trace, int n_rbg, double sigma_db, double rho, uint64_t seed);
    // Advance fading by one TTI and recompute per-RBG CQI.
    void step(int64_t tti);
    [[nodiscard]] std::span<const uint8_t> cqi() const { return cqi_; }
    [[nodiscard]] double wideband_cqi() const { return wideband_; }

private:
    CqiTrace trace_;
    double sigma_db_, rho_;
    std::mt19937_64 rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    std::vector<double> fading_db_;
    std::vector<uint8_t> cqi_;
    double wideband_ = 0.0;
};

}  // namespace sched
