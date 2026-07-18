#!/usr/bin/env python3
"""Build a small stratified eval set from the LinAdapt-AEC train corpus.

Source: BlackstarComputers/linadapt-aec-linear-100h-delay12ms-unaligned-max32ms
        (private, train-only, 33,687 rows / 90.4 h).

We carve out a tiny, deterministic, held-out eval split: PER_SCENARIO rows from
each of the 3 scenarios (double_talk / near_only / far_only), spread across the
delay / SER / SNR sweeps so the eval touches the full operating range rather than
one corner of it. Rows are byte-identical to the source (audio + oracle filter
bytes + schema metadata all preserved via pyarrow Table.take), so metrics
computed here are directly comparable to the parent corpus.

All 30 rows are drawn from a single source shard (each shard already contains
>=10 of every scenario), which keeps the build to one ~800 MB download.
"""
from __future__ import annotations

import argparse
import pyarrow as pa
import pyarrow.parquet as pq

SCENARIOS = ["double_talk", "near_only", "far_only"]
# Primary sweep axis to spread across, per scenario (falls back gracefully to
# whatever is non-null). double_talk/far_only carry an echo delay; near_only has
# no echo (delay 0), so spread it across its noise level instead.
SPREAD_KEYS = {
    "double_talk": ["ser_db", "delay_samples", "snr_db"],
    "far_only": ["delay_samples", "snr_db"],
    "near_only": ["snr_db", "duration_s"],
}


def evenly_spaced(n_total: int, k: int) -> list[int]:
    """k evenly spaced indices in [0, n_total) (inclusive of both ends)."""
    if k >= n_total:
        return list(range(n_total))
    return [round(i * (n_total - 1) / (k - 1)) for i in range(k)]


def select_indices(tbl: pa.Table, per_scenario: int) -> list[int]:
    scen = tbl["scenario"].to_pylist()
    chosen: list[int] = []
    for s in SCENARIOS:
        rows = [i for i, v in enumerate(scen) if v == s]
        keys = SPREAD_KEYS[s]

        def sort_key(i: int):
            # Sort by the sweep axes (None sorts last), id as final tiebreak ->
            # fully deterministic, independent of source row order.
            return tuple(
                (tbl[k][i].as_py() is None, tbl[k][i].as_py()) for k in keys
            ) + (tbl["id"][i].as_py(),)

        rows.sort(key=sort_key)
        picks = [rows[j] for j in evenly_spaced(len(rows), per_scenario)]
        chosen.extend(picks)
    return sorted(chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source shard .parquet")
    ap.add_argument("--out", required=True, help="output eval .parquet")
    ap.add_argument("--per-scenario", type=int, default=10)
    args = ap.parse_args()

    src = pq.read_table(args.src)  # keeps HF 'huggingface' schema metadata
    idx = select_indices(src, args.per_scenario)
    out = src.take(idx)
    assert out.schema.metadata == src.schema.metadata, "lost schema metadata"

    pq.write_table(out, args.out, compression="zstd")

    scen = out["scenario"].to_pylist()
    print(f"wrote {out.num_rows} rows -> {args.out}")
    for s in SCENARIOS:
        n = scen.count(s)
        dur = sum(
            out["duration_s"][i].as_py()
            for i in range(out.num_rows)
            if scen[i] == s
        )
        print(f"  {s:12s} {n:2d} rows  {dur/60:.1f} min")


if __name__ == "__main__":
    main()
