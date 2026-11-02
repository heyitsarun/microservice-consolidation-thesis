"""
Build per-service self-loop (um==dm) call aggregates from ALL Alibaba
MSCallGraph trace files, for use as a node feature (self-call ratio)
in Phase 3 GNN embeddings.

Usage:
    python3 build_self_loop_stats.py /path/to/data/CallGraph self_loop_stats.csv
"""
import sys
import glob
import os
import subprocess
import pandas as pd

NON_SERVICE_TOKENS = {"USER", "UNKNOWN", "UNAVAILABLE"}

DTYPES = {
    "timestamp": "int64",
    "traceid": "string",
    "service": "string",
    "rpc_id": "string",
    "rpctype": "string",
    "um": "string",
    "uminstanceid": "string",
    "interface": "string",
    "dm": "string",
    "dminstanceid": "string",
    # "rt" intentionally left out of forced dtype — not needed for this script
}

CACHE_DIR = "cache/self_loop_partials"


def process_file(path: str):
    df = pd.read_csv(path, dtype=DTYPES, on_bad_lines="skip", engine="c")

    non_service_mask = ~df["um"].isin(NON_SERVICE_TOKENS) & ~df["dm"].isin(NON_SERVICE_TOKENS)
    self_loop_mask = df["um"] == df["dm"]
    self_rows = df.loc[non_service_mask & self_loop_mask]

    partial = (
        self_rows.groupby("um")
        .size()
        .reset_index(name="self_call_count")
        .rename(columns={"um": "service"})
    )
    return partial, len(self_rows)


def combine(all_parts: list) -> pd.DataFrame:
    combined = pd.concat(all_parts, ignore_index=True)
    return combined.groupby("service").agg(self_call_count=("self_call_count", "sum")).reset_index()


if __name__ == "__main__":
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_path = sys.argv[2] if len(sys.argv) > 2 else "self_loop_stats.csv"
    os.makedirs(CACHE_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, "CallGraph_*.csv")))
    if not files:
        print(f"No CallGraph_*.csv files found in {in_dir}")
        sys.exit(1)
    print(f"Found {len(files)} files to process")

    parts = []
    total_self_rows = 0

    for i, f in enumerate(files, 1):
        fname = os.path.basename(f)
        cache_path = os.path.join(CACHE_DIR, fname.replace(".csv", "_partial.csv"))
        stats_path = os.path.join(CACHE_DIR, fname.replace(".csv", "_stats.csv"))

        if os.path.exists(cache_path) and os.path.exists(stats_path):
            partial = pd.read_csv(cache_path)
            n_self = int(pd.read_csv(stats_path).iloc[0]["n_self"])
            print(f"  [{i}/{len(files)}] {fname}: loaded from cache")
        else:
            partial, n_self = process_file(f)
            partial.to_csv(cache_path, index=False)
            pd.DataFrame([{"n_self": n_self}]).to_csv(stats_path, index=False)
            print(f"  [{i}/{len(files)}] {fname}: {n_self:,} self-loop rows")

        parts.append(partial)
        total_self_rows += n_self

    combined = combine(parts)

    print("\n=== Combined Self-Loop Stats ===")
    print(f"total_self_loop_rows: {total_self_rows:,}")
    print(f"  (cross-check: should equal GRAPH-03's self_call_rows = 30,413,196 exactly — "
          f"same filter logic, independent script)")
    print(f"services_with_self_calls: {len(combined):,}")
    print(f"max self_call_count: {combined['self_call_count'].max():,}")

    combined.to_csv(out_path, index=False)
    print(f"\nWrote {len(combined):,} rows to {out_path}")
