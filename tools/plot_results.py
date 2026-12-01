"""Summarise results/eval.csv (from sched_eval) and results/train_log.csv into figures and a
markdown table. Every number comes from those CSV files.

Usage: python tools/plot_results.py --results results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["RR", "MaxCI", "PF", "M-LWDF", "Learned-fp32", "Learned-fp32-fused", "Learned-int8"]
COLORS = {"RR": "#9ca3af", "MaxCI": "#a855f7", "PF": "#2f6db5", "M-LWDF": "#2a9d6f",
          "Learned-fp32": "#d9822b", "Learned-fp32-fused": "#f59e0b",
          "Learned-int8": "#b45309"}


def ci95(x: pd.Series) -> float:
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    args = p.parse_args()
    res = Path(args.results)
    d = pd.read_csv(res / "eval.csv")
    metrics = {"objective": "objective J (higher is better)",
               "urllc_violation_rate": "URLLC deadline-violation rate",
               "embb_mean_mbps": "mean eMBB throughput per UE (Mbps)",
               "embb_jain": "eMBB Jain fairness index"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (m, label) in zip(axes.flat, metrics.items(), strict=True):
        for s in [x for x in ORDER if x in set(d.scheduler)]:
            g = d[d.scheduler == s].groupby("n_embb")[m].agg(["mean", ci95]).reset_index()
            ax.errorbar(g.n_embb, g["mean"], yerr=g.ci95, marker="o", ms=3, capsize=2,
                        label=s, color=COLORS[s], ls="--" if s.endswith("int8") else "-")
        ax.set_xlabel("eMBB UEs (4 Mbps each) + 4 URLLC + 6 MTC")
        ax.set_ylabel(label)
        if m == "objective":
            ax.set_ylim(bottom=max(d[m].min(), -25))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Held-out ColO-RAN CQI traces, mean and 95% CI over seeds")
    fig.tight_layout()
    fig.savefig(res / "eval.png", dpi=150)
    plt.close(fig)

    lat = d.groupby("scheduler")[["decision_ns_mean", "decision_ns_p99", "state_bytes"]].median()
    lat = lat.reindex([x for x in ORDER if x in lat.index])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(lat.index, lat.decision_ns_mean / 1000, color=[COLORS[s] for s in lat.index])
    ax.invert_yaxis()
    ax.set_xlabel("scheduler wall time per 1 ms TTI (us), median over runs")
    fig.savefig(res / "decision_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    log = pd.read_csv(res / "train_log.csv")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(log.iter, log.best, label="best candidate")
    ax.plot(log.iter, log.elite_mean, label="elite mean")
    ax.plot(log.iter, log.population_mean, label="population mean")
    ax.set_xlabel("CEM iteration")
    ax.set_ylabel("objective on training episodes")
    ax.set_ylim(bottom=max(log.population_mean.min(), -25))
    ax.legend(fontsize=8)
    fig.savefig(res / "training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = (d.groupby(["n_embb", "scheduler"])
               [["objective", "embb_mean_mbps", "embb_jain", "urllc_violation_rate",
                 "mtc_delay_p95_ms", "cell_mbps"]].mean().round(3).reset_index())
    summary["scheduler"] = pd.Categorical(summary.scheduler, ORDER, ordered=True)
    summary = summary.sort_values(["n_embb", "scheduler"])
    lat_t = lat.assign(decision_us_mean=(lat.decision_ns_mean / 1000).round(2),
                       decision_us_p99=(lat.decision_ns_p99 / 1000).round(2),
                       tti_budget_share=(lat.decision_ns_mean / 1e6).map(lambda x: f"{x:.2%}"))
    lat_t = lat_t[["decision_us_mean", "decision_us_p99", "tti_budget_share", "state_bytes"]]
    with (res / "summary.md").open("w") as f:
        f.write("## Scheduler comparison (mean over seeds)\n\n")
        f.write(summary.to_markdown(index=False))
        f.write("\n\n## Decision cost per TTI (median over runs)\n\n")
        f.write(lat_t.reset_index().to_markdown(index=False))
        f.write("\n")
    print(f"wrote figures and {res / 'summary.md'}")


if __name__ == "__main__":
    main()
