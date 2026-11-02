"""
Build a combined service-level dependency graph from ALL Alibaba MSCallGraph
trace files in a directory.

Usage:
    python3 build_graph_full.py /path/to/data/CallGraph output_edges.csv
"""
import sys
import glob
import os
import re
import subprocess
import pandas as pd

NON_SERVICE_TOKENS = {"USER", "UNKNOWN", "UNAVAILABLE"}
SERVICE_PATTERN = re.compile(r"^MS_\d+$")

DTYPES = {
    "timestamp": "int64", "traceid": "string", "service": "string",
    "rpc_id": "string", "rpctype": "string", "um": "string",
    "uminstanceid": "string", "interface": "string", "dm": "string",
    "dminstanceid": "string",
}

CACHE_DIR = "cache/graph_partials"


def count_lines(path: str) -> int:
    result = subprocess.run(["wc", "-l", path], capture_output=True, text=True, check=True)
    return int(result.stdout.split()[0])


def is_legit(x: str) -> bool:
    return bool(SERVICE_PATTERN.match(x)) or x in NON_SERVICE_TOKENS


def process_file(path: str):
    total_lines = count_lines(path)
    n_data_lines = total_lines - 1

    df = pd.read_csv(path, dtype=DTYPES, on_bad_lines="skip", engine="c")
    n_valid = len(df)
    n_malformed = n_data_lines - n_valid

    # Catches a second malformation category that on_bad_lines="skip" does NOT
    # catch — rows with exactly one extra field (the 12-field duplicate-rpc_id
    # pattern) where pandas' C engine silently truncates the trailing field
    # instead of dropping the row, shifting every later column's semantic
    # content one slot left. These rows parse with the "right" shape (11
    # fields) so on_bad_lines never flags them, but um/dm end up holding
    # garbage instead of real service identifiers. Confirmed empirically.
    valid_format_mask = df["um"].apply(is_legit) & df["dm"].apply(is_legit)
    n_format_invalid = int((~valid_format_mask).sum())
    df = df.loc[valid_format_mask]

    df["rt"] = pd.to_numeric(df["rt"], errors="coerce")
    n_bad_rt = int(df["rt"].isna().sum())

    non_service_mask = ~df["um"].isin(NON_SERVICE_TOKENS) & ~df["dm"].isin(NON_SERVICE_TOKENS)
    self_loop_mask = df["um"] == df["dm"]
    n_self_calls = int((non_service_mask & self_loop_mask).sum())
    n_sentinel_excluded = int((~non_service_mask).sum())

    valid = df.loc[non_service_mask & ~self_loop_mask]
    n_graph_rows = len(valid)

    partial = valid.groupby(["um", "dm"]).agg(
        call_count=("rt", "size"),
        rt_sum=("rt", "sum"),
    ).reset_index()

    type_counts = valid.groupby(["um", "dm", "rpctype"]).size().reset_index(name="n")

    return (partial, type_counts, n_data_lines, n_valid, n_malformed, n_format_invalid,
            n_self_calls, n_bad_rt, n_sentinel_excluded, n_graph_rows)


def combine(all_parts: list, all_type_parts: list) -> pd.DataFrame:
    combined = pd.concat(all_parts, ignore_index=True)
    totals = combined.groupby(["um", "dm"]).agg(
        call_count=("call_count", "sum"),
        rt_sum=("rt_sum", "sum"),
    ).reset_index()
    totals["avg_rt"] = totals["rt_sum"] / totals["call_count"]

    combined_types = pd.concat(all_type_parts, ignore_index=True)
    by_type = combined_types.groupby(["um", "dm", "rpctype"]).agg(n=("n", "sum")).reset_index()
    dominant = (
        by_type.sort_values("n", ascending=False)
        .drop_duplicates(subset=["um", "dm"])[["um", "dm", "rpctype"]]
        .rename(columns={"rpctype": "dominant_rpctype"})
    )

    edges = totals.merge(dominant, on=["um", "dm"], how="left").drop(columns=["rt_sum"])
    return edges


if __name__ == "__main__":
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_path = sys.argv[2] if len(sys.argv) > 2 else "combined_edges.csv"
    os.makedirs(CACHE_DIR, exist_ok=True)

    files = sorted(glob.glob(os.path.join(in_dir, "CallGraph_*.csv")))
    if not files:
        print(f"No CallGraph_*.csv files found in {in_dir}")
        sys.exit(1)
    print(f"Found {len(files)} files to process")

    parts, type_parts = [], []
    total_rows = valid_rows = malformed_rows = format_invalid_rows = 0
    self_call_rows = bad_rt_rows = sentinel_rows = graph_rows = 0

    for i, f in enumerate(files, 1):
        fname = os.path.basename(f)
        cache_path = os.path.join(CACHE_DIR, fname.replace(".csv", "_partial.csv"))
        type_cache_path = os.path.join(CACHE_DIR, fname.replace(".csv", "_typecounts.csv"))
        stats_path = os.path.join(CACHE_DIR, fname.replace(".csv", "_stats.csv"))

        if os.path.exists(cache_path) and os.path.exists(type_cache_path) and os.path.exists(stats_path):
            partial = pd.read_csv(cache_path)
            type_counts = pd.read_csv(type_cache_path)
            stats = pd.read_csv(stats_path).iloc[0]
            n_total, n_valid, n_malformed, n_format_invalid, n_self, n_bad_rt, n_sentinel, n_graph = (
                int(stats["n_total"]), int(stats["n_valid"]), int(stats["n_malformed"]),
                int(stats["n_format_invalid"]), int(stats["n_self"]), int(stats["n_bad_rt"]),
                int(stats["n_sentinel"]), int(stats["n_graph"]),
            )
            print(f"  [{i}/{len(files)}] {fname}: loaded from cache")
        else:
            (partial, type_counts, n_total, n_valid, n_malformed, n_format_invalid,
             n_self, n_bad_rt, n_sentinel, n_graph) = process_file(f)
            partial.to_csv(cache_path, index=False)
            type_counts.to_csv(type_cache_path, index=False)
            pd.DataFrame([{
                "n_total": n_total, "n_valid": n_valid, "n_malformed": n_malformed,
                "n_format_invalid": n_format_invalid, "n_self": n_self, "n_bad_rt": n_bad_rt,
                "n_sentinel": n_sentinel, "n_graph": n_graph,
            }]).to_csv(stats_path, index=False)
            print(f"  [{i}/{len(files)}] {fname}: {n_total:,} rows "
                  f"({n_valid:,} valid, {n_malformed} malformed, {n_format_invalid} format-invalid, "
                  f"{n_self} self-calls excluded, {n_bad_rt} non-numeric rt, "
                  f"{n_sentinel} sentinel-excluded, {n_graph} used in graph)")

        parts.append(partial)
        type_parts.append(type_counts)
        total_rows += n_total; valid_rows += n_valid; malformed_rows += n_malformed
        format_invalid_rows += n_format_invalid
        self_call_rows += n_self; bad_rt_rows += n_bad_rt
        sentinel_rows += n_sentinel; graph_rows += n_graph

    edges = combine(parts, type_parts)

    print("\n=== Combined Stats ===")
    print(f"total_rows: {total_rows:,}")
    print(f"valid_rows (n_total - n_malformed, successfully parsed): {valid_rows:,}")
    print(f"malformed_rows (wrong field count, dropped by on_bad_lines): {malformed_rows:,}")
    print(f"format_invalid_rows (right field count but um/dm garbage after "
          f"the 12-field truncation bug, dropped by explicit check): {format_invalid_rows:,}")
    print(f"sentinel_excluded_rows (USER/UNKNOWN/UNAVAILABLE): {sentinel_rows:,}")
    print(f"self_call_rows (excluded): {self_call_rows:,}")
    print(f"graph_rows (used in edge aggregation): {graph_rows:,}")
    print(f"bad_rt_rows (non-numeric 'rt', coerced to NaN): {bad_rt_rows:,}")
    print(f"unique_services: {len(set(edges['um']) | set(edges['dm'])):,}")
    print(f"unique_edges: {len(edges):,}")

    edges.to_csv(out_path, index=False)
    print(f"\nWrote {len(edges):,} edges to {out_path}")