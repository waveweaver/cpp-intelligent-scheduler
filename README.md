# cpp-intelligent-scheduler

A C++20 downlink MAC scheduling simulator that compares conventional schedulers (round robin,
max C/I, proportional fair, M-LWDF) with a **learned policy**: a small neural network that
scores (UE, resource block group) pairs, trained in C++ with the cross-entropy method and run
with hand-written fp32 and int8 inference. Channels are driven by real CQI traces from the
ColO-RAN dataset (Colosseum emulator). Everything here was written for this project; see
[ATTRIBUTION.md](ATTRIBUTION.md).

**Numerology: LTE, not 5G NR.** The simulator uses LTE numerology: 15 kHz subcarrier spacing,
a 1 ms TTI, a 10 MHz carrier with 50 PRBs, and the LTE 4-bit CQI table from TS 36.213. It does
not model NR numerologies (30 kHz and wider spacing, shorter slots), NR CQI or MCS tables, HARQ
timing or CSI delay, so its results are not claims about a 5G NR scheduler.

This is a simulator, not a RAN stack: it does not connect to srsRAN, OCUDU or
OpenAirInterface, and the learned policy has not run on a live base station.

## What is simulated

| Part | Model |
|---|---|
| Grid | 10 MHz, 50 PRBs in 17 resource block groups (last RBG has 2 PRBs, as in ColO-RAN), 1 ms TTI |
| Link | 3GPP TS 36.213 4-bit CQI to spectral-efficiency table; 126 data REs per PRB per TTI |
| Channel | Wideband CQI from **real ColO-RAN traces** (250 ms reports); per-RBG fast fading is **synthetic** (AR(1) Gaussian in dB, sigma 3 dB, rho 0.9), because the traces have no frequency-selective information |
| HARQ | 10% transport-block error rate; failed data stays queued and is rescheduled |
| Traffic | eMBB: 4 Mbps constant bitrate. URLLC: Poisson 500 pkt/s of 250 B with a **5 ms deadline** (late packets are dropped and counted). MTC: Poisson 30 pkt/s of 125 B |
| Cell load | 1-8 eMBB UEs + 4 URLLC + 6 MTC UEs. The offered eMBB load (4 Mbps per UE) ranges from below to well above what the cell carries (`cell_mbps` in `results/eval.csv`), so loads range from light to heavily overloaded |

Training uses CQI traces from ColO-RAN configurations tr0-tr19; evaluation uses traces from
tr20-tr27 and simulation seeds the trainer never used.

## Schedulers

All schedulers assign each RBG in turn to one UE; a UE stops being eligible once this TTI's
grants cover its queue.

| Scheduler | Metric for UE i on RBG k |
|---|---|
| RR | channel-blind rotation |
| Max C/I | achievable rate r(i,k) |
| PF | r(i,k) / average served rate (EWMA, 100 TTIs) |
| M-LWDF | PF metric x head-of-line delay x -ln(0.01) / deadline for URLLC; PF otherwise |
| **Learned** | an 8-16-1 ReLU network on 8 features: rate, average rate, PF ratio, urgency (delay / deadline), backlog, traffic class |

The learned policy has 161 parameters (8 × 16 weights + 16 biases in the hidden layer, 16
weights + 1 bias in the output) and is trained by the **cross-entropy method**: 40 iterations
of 32 candidate weight vectors, each scored on three 3-second simulations, refitting a Gaussian
to the best 6. The objective rewards proportional fairness for eMBB and penalises URLLC
deadline misses (x20) and MTC 95th-percentile delay above 100 ms. Training runs on 8 threads;
the per-iteration scores are in `results/train_log.csv`.

## Results

Every number below comes from `results/eval.csv` (5 load levels x 10 seeds x 7 schedulers,
10 s each, held-out traces) and `results/bench.csv` (Google Benchmark, 5 repetitions), both
written by the commands under [Where the numbers come from](#where-the-numbers-come-from).
Measured on one laptop CPU, MSVC Release build, single thread.

### Scheduling quality (mean over 10 seeds)

| eMBB UEs | Scheduler | Objective J | eMBB Mbps per UE | eMBB Jain | URLLC deadline misses | MTC p95 delay |
|---|---|---|---|---|---|---|
| 2 | PF | 1.147 | 3.33 | 0.994 | 0.2% | 2 ms |
| 2 | M-LWDF | **1.175** | 3.34 | 0.994 | 0.1% | 2 ms |
| 2 | Learned | 1.160 | 3.30 | 0.980 | 0.1% | 2 ms |
| 2 | Max C/I | -0.462 | 3.93 | 0.999 | 9.1% | 5.6 ms |
| 8 | PF | -1.070 | 1.33 | 0.985 | 6.7% | 2 ms |
| 8 | M-LWDF | **0.156** | 1.26 | 0.985 | 0.3% | 2 ms |
| 8 | Learned | 0.121 | 1.19 | 0.941 | 0.1% | 2 ms |
| 8 | Max C/I | -14.0 | 1.89 | 0.722 | 59.7% | 318 ms |
| 8 | RR | -9.881 | 0.90 | 0.977 | 48.8% | 3.3 ms |

* **Max C/I** gets the most cell throughput but starves URLLC (60% of packets miss their
  5 ms deadline at 8 eMBB UEs) and is unfair to eMBB UEs.
* **PF** is fair but, being deadline-blind, misses 6.7% of URLLC deadlines when overloaded.
* **M-LWDF** is the best scheduler overall at every load, as queueing theory predicts for a
  mix of delay-sensitive and best-effort traffic.
* **The learned policy** beats PF, RR and Max C/I under load and keeps URLLC misses at or below
  0.1% everywhere, but does not beat M-LWDF: it gives up about 6% of eMBB throughput and some
  eMBB fairness (Jain 0.94 vs 0.985) to protect URLLC more than the objective requires. It
  learned a deadline-aware policy from reward alone, but a hand-designed rule with the right
  structure is still slightly better here.

![evaluation](results/eval.png)

### Decision cost (one call to `schedule()`, median of 5 repetitions)

| Scheduler | 8 UEs | 32 UEs | 128 UEs |
|---|---|---|---|
| RR | 0.22 us | 0.22 us | 0.28 us |
| PF | 0.93 us | 3.3 us | 14.6 us |
| M-LWDF | 2.1 us | 7.5 us | 30.3 us |
| Learned, fp32 | 27.3 us | 109 us | 443 us |
| **Learned, fp32 fused** | **10.8 us** | **43.8 us** | **179 us** |
| Learned, int8 | 66.4 us | 267 us | **1,080 us** |

* **Fusion, 2.5x faster.** Only 2 of the 8 features (the RBG's rate and the PF ratio) change
  from one RBG to the next, so the fused path computes the other 6 features' first-layer
  contribution once per UE per TTI. A test checks it makes the same decisions as the plain
  path; the evaluation shows identical results except for rare near-ties where the different
  floating-point summation order flips a decision (eMBB Jain 0.940 vs 0.941 at 8 UEs).
* **Naive int8 is slower, not faster.** Quantising each input on the fly and computing in
  scalar int32 costs more than it saves for a 161-parameter network, and at 128 UEs it
  exceeds the 1 ms TTI budget. int8 pays off with SIMD integer dot products (e.g. AVX-VNNI,
  ARM SDOT) and larger layers, not with a scalar implementation of a tiny model.
* Even fused, the learned policy costs 5-6x M-LWDF per TTI; with 128 UEs it uses 18% of a
  1 ms TTI on one core (179 us / 1,000 us).

Model size: 644 B in fp32 (161 parameters x 4 B, `Mlp::float_bytes`) vs 280 B in int8 (144
int8 weights plus 17 float biases and 17 float scales, `Mlp::int8_bytes` in `src/mlp.cpp`).
Both follow from the 8-16-1 shape; the `state_bytes` column of `results/eval.csv` includes
them plus the scheduler's working buffers.

## Where the numbers come from

| README section | Command | Output file |
|---|---|---|
| Scheduling quality table and the bullets under it | `./build/sched_eval --traces data/coloran_cqi_traces.csv --model results/model.txt --loads 1,2,4,6,8 --seeds 10 --tti 10000 --out results/eval.csv` | `results/eval.csv` (one row per load, seed and scheduler) |
| Scheduling quality, mean over seeds | `python tools/plot_results.py --results results` (reads `results/eval.csv`) | `results/summary.md`, `results/eval.png`, `results/decision_time.png` |
| Learned policy weights and training curve | `./build/sched_train --traces data/coloran_cqi_traces.csv --iters 40 --pop 32 --elite 6 --episodes 3 --tti 3000 --threads 8 --seed 1 --out results/model.txt --log results/train_log.csv` | `results/model.txt`, `results/train_log.csv` (plotted to `results/training.png` by `plot_results.py`) |
| Decision cost table | `./build/sched_bench --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=results/bench.csv --benchmark_out_format=csv` | `results/bench.csv` (`real_time` of the `_median` rows, ns) |

The percentages and ratios in the prose (6% of eMBB throughput, 2.5x for fusion, 5-6x M-LWDF,
18% of the TTI) are quotients of values in `results/summary.md` and `results/bench.csv`. The
model size and parameter count follow from the network shape, as stated above. The values in
"What is simulated" and "Schedulers" are inputs set in the source code and on the command
lines above, not results. `sched_train` and `sched_eval` need the ColO-RAN traces, which are
not committed (see [ATTRIBUTION.md](ATTRIBUTION.md)); timings depend on the machine.

## Run it

Requirements: a C++20 compiler (GCC 11+, Clang 14+, MSVC 19.3x+), CMake 3.20+, and internet
access at configure time (GoogleTest and Google Benchmark are fetched by CMake).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

On Windows with Visual Studio 2022, `build_msvc.cmd` does the same.

With the ColO-RAN traces (needs the processed data from
[oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics)):

```bash
python tools/export_traces.py --processed ../oran-kpi-analytics/data/processed \
                              --out data/coloran_cqi_traces.csv
./build/sched_train --traces data/coloran_cqi_traces.csv --iters 40 --pop 32 --elite 6 \
                    --episodes 3 --tti 3000 --threads 8 --seed 1 \
                    --out results/model.txt --log results/train_log.csv
./build/sched_eval  --traces data/coloran_cqi_traces.csv --model results/model.txt \
                    --loads 1,2,4,6,8 --seeds 10 --tti 10000 --out results/eval.csv
./build/sched_bench --benchmark_repetitions=5 --benchmark_report_aggregates_only=true \
                    --benchmark_out=results/bench.csv --benchmark_out_format=csv
python tools/plot_results.py --results results
```

Without traces, every program falls back to synthetic AR(1) CQI traces (that is what the
tests and CI use).

## Tests

GoogleTest: the CQI table and grid (17 RBGs, short last RBG, plausible 10 MHz peak
rate); traffic sources (exact CBR rate, Poisson mean); scheduler properties (RR splits
evenly, Max C/I picks the best channel, PF converges to equal time shares under static
channels, M-LWDF serves an urgent URLLC packet first, no over-granting of small queues, empty
cells); MLP forward pass against hand-computed values, int8 error and decision agreement with
fp32, save/load; fused vs plain decisions; simulator conservation, determinism per seed,
Max C/I being less fair than PF under overload, and the objective's URLLC penalty.

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) builds with GCC and Clang on Ubuntu,
runs the tests and a short train/eval/benchmark smoke run. It was developed with MSVC; the
GCC and Clang builds are exercised only by CI.

## Limitations

* **Simulation.** No PHY, no real HARQ timing, a fixed BLER, and synthetic frequency-selective
  fading on top of real wideband CQI. Absolute throughputs are not those of a real cell.
* **One cell**, no inter-cell interference, no slicing constraints.
* **The learned policy is small and trained briefly** (40 CEM iterations). It does not beat
  M-LWDF; its value here is as a worked example of training, deploying and costing a learned
  scheduler, not as a better scheduler.
* **Timings** are from one laptop core; a production scheduler runs on dedicated cores with
  real-time scheduling.

## Authorship

Designed, built and maintained by Harsha Guntaka ([@waveweaver](https://github.com/waveweaver)).
Upstream code, datasets and models are credited in [ATTRIBUTION.md](ATTRIBUTION.md); see also
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

MIT ([LICENSE](LICENSE)). The ColO-RAN traces are derived from GPL-3.0 data and are not
committed.
