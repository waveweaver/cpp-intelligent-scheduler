"""Export per-UE downlink CQI traces from the ColO-RAN dataset for the simulator.

Needs the processed Parquet tables from oran-kpi-analytics (`orankpi ingest`). Each trace is
one UE's wideband CQI reports (every 250 ms) from 60 s into a run, 1,600 reports = 400 s.
Train traces come from RBG configurations tr0-tr19, test traces from tr20-tr27, so the
learned policy is evaluated on channel traces it never saw.

The ColO-RAN data is GPL-3.0 (Polese, Bonati, D'Oro, Basagni, Melodia); the exported traces
are derived from it and are therefore not committed to this MIT-licensed repository.

Usage: python tools/export_traces.py --processed ../oran-kpi-analytics/data/processed \
                                     --out data/coloran_cqi_traces.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

LENGTH = 1600


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--processed", required=True)
    p.add_argument("--out", default="data/coloran_cqi_traces.csv")
    p.add_argument("--per-split", type=int, default=150)
    args = p.parse_args()

    from orankpi.db import connect

    con = connect(Path(args.processed), memory_limit="1GB", threads=2)
    rows = con.sql(f"""
        WITH s AS (
          SELECT sched_dir, tr, exp, bs, imsi,
                 list(dl_cqi ORDER BY t_s) AS cqi,
                 CASE WHEN tr < 20 THEN 'train' ELSE 'test' END AS split
          FROM active WHERE dataset = 'coloran'
          GROUP BY ALL HAVING count(*) >= {LENGTH})
        SELECT * FROM s
        QUALIFY row_number() OVER (PARTITION BY split ORDER BY hash(sched_dir, tr, exp, bs, imsi))
                <= {args.per_split}
    """).fetchall()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("# ColO-RAN dl_cqi traces (GPL-3.0 source data), 250 ms per sample\n")
        for sched_dir, tr, exp, bs, imsi, cqi, split in rows:
            vals = ",".join(f"{v:.2f}" for v in cqi[:LENGTH])
            f.write(f"s{sched_dir}-tr{tr}-e{exp}-bs{bs}-{imsi % 1000},{split},{vals}\n")
    n_train = sum(r[-1] == "train" for r in rows)
    print(f"wrote {out}: {n_train} train, {len(rows) - n_train} test traces")


if __name__ == "__main__":
    main()
