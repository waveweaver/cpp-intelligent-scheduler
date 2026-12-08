# Attribution

## Code

All source code in this repository was written for this project. No code is copied from
srsRAN, OCUDU, OpenAirInterface or ONNX Runtime; those projects were references for how
production MAC schedulers are structured (per-slot resource assignment over RBGs, a
scheduling-metric interface, HARQ handling), not sources of code.

Build-time dependencies, downloaded by CMake and not committed:

| Dependency | Version | License |
|---|---|---|
| [GoogleTest](https://github.com/google/googletest) | v1.15.2 | BSD-3-Clause |
| [Google Benchmark](https://github.com/google/benchmark) | v1.9.1 | Apache-2.0 |

Python tools (installed separately, not committed): `tools/plot_results.py` uses
[pandas](https://github.com/pandas-dev/pandas) (BSD-3-Clause),
[NumPy](https://github.com/numpy/numpy) (BSD-3-Clause),
[Matplotlib](https://github.com/matplotlib/matplotlib) (Matplotlib licence, BSD-style) and
[tabulate](https://github.com/astanin/python-tabulate) (MIT, for `DataFrame.to_markdown`);
`tools/export_traces.py` uses the `orankpi` package from
[oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics) (MIT). Their versions
were not recorded.

## Algorithms and standards

* CQI to spectral-efficiency mapping: 3GPP TS 36.213, Table 7.2.3-1 (4-bit CQI table).
* Proportional fair scheduling: A. Jalali, R. Padovani, R. Pankaj, "Data throughput of
  CDMA-HDR," IEEE VTC 2000; P. Viswanath, D. Tse, R. Laroia, "Opportunistic beamforming using
  dumb antennas," IEEE Trans. Inf. Theory, 2002.
* M-LWDF: M. Andrews, K. Kumaran, K. Ramanan, A. Stolyar, P. Whiting, R. Vijayakumar,
  "Providing quality of service over a shared wireless link," IEEE Communications Magazine,
  2001.
* Cross-entropy method: R. Rubinstein, "The cross-entropy method for combinatorial and
  continuous optimization," Methodology and Computing in Applied Probability, 1999.

## Data

The CQI traces that drive the experiments are exported from the ColO-RAN dataset
([wineslab/colosseum-oran-coloran-dataset](https://github.com/wineslab/colosseum-oran-coloran-dataset)
at commit `bd86629d07d5fbfb778ebe3afd9d0b05e5191c6b`, the commit pinned by oran-kpi-analytics;
M. Polese, L. Bonati, S. D'Oro, S. Basagni, T. Melodia, Northeastern University; GPL-3.0)
with `tools/export_traces.py`, which reads the Parquet tables produced by
[oran-kpi-analytics](https://github.com/waveweaver/oran-kpi-analytics). The traces are
derived from GPL-3.0 data and are not committed. Without them, the programs fall back to
synthetic AR(1) traces (used by the tests and CI).
