import os
import time
import subprocess
import pandas as pd

DATA_DIR = os.path.expanduser("~/microservice-thesis/data/raw/CallGraph")
CACHE_PATH = os.path.expanduser("~/microservice-thesis/cache/eda07_cross_file_summary.csv")
NON_SERVICE = {"USER", "UNKNOWN", "UNAVAILABLE"}


def count_lines(path):
    result = subprocess.run(["wc", "-l", path], capture_output=True, text=True, check=True)
    return int(result.stdout.split()[0])


def process_file(fpath):
    total_lines = count_lines(fpath)          # includes header
    n_data_lines = total_lines - 1

    df_i = pd.read_csv(fpath, on_bad_lines="skip", engine="c")
    n_valid = len(df_i)
    n_bad = n_data_lines - n_valid

    um_bad = df_i["um"].isin(NON_SERVICE)
    dm_bad = df_i["dm"].isin(NON_SERVICE)
    n_nonservice = int((um_bad | dm_bad).sum())

    del df_i, um_bad, dm_bad
    return n_data_lines, n_valid, n_bad, n_nonservice


def main():
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))

    done_df = pd.read_csv(CACHE_PATH) if os.path.exists(CACHE_PATH) else pd.DataFrame()
    results = done_df.to_dict("records")
    done_files = set(done_df["file"]) if not done_df.empty else set()

    # Validate the new C-engine method against the known-correct result for file 0
    # before trusting it for the other 39 files.
    if "CallGraph_0.csv" in done_files:
        check_path = os.path.join(DATA_DIR, "CallGraph_0.csv")
        _, _, n_bad_check, _ = process_file(check_path)
        cached_bad = int(done_df.loc[done_df["file"] == "CallGraph_0.csv", "malformed_rows"].iloc[0])
        if n_bad_check != cached_bad:
            raise RuntimeError(
                f"C-engine method disagrees with earlier result: got {n_bad_check} malformed rows, "
                f"cached value was {cached_bad}. Stopping — do not trust this method until resolved."
            )
        print(f"Validation OK: C-engine method matches cached malformed count ({n_bad_check}) for CallGraph_0.csv", flush=True)

    for i, fname in enumerate(files, 1):
        if fname in done_files:
            print(f"[{i:2d}/{len(files)}] {fname}: already cached, skipping", flush=True)
            continue

        fpath = os.path.join(DATA_DIR, fname)
        t0 = time.time()
        n_total, n_valid, n_bad, n_nonservice = process_file(fpath)
        elapsed = time.time() - t0

        results.append({
            "file": fname,
            "total_rows": n_total,
            "valid_rows": n_valid,
            "malformed_rows": n_bad,
            "malformed_pct": n_bad / n_total * 100,
            "nonservice_rows": n_nonservice,
            "nonservice_pct": n_nonservice / n_valid * 100,
            "seconds": elapsed,
        })

        print(f"[{i:2d}/{len(files)}] {fname}: {n_total:,} rows | "
              f"malformed {n_bad} ({n_bad/n_total*100:.4f}%) | "
              f"non-service {n_nonservice/n_valid*100:.2f}% | {elapsed:.1f}s",
              flush=True)

        pd.DataFrame(results).to_csv(CACHE_PATH, index=False)

    print(f"\nDone. Wrote {len(results)} rows to {CACHE_PATH}", flush=True)


if __name__ == "__main__":
    main()
