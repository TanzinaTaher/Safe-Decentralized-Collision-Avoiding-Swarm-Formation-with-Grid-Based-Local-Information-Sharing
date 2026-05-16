"""Summarize results.csv into per-regime mean metrics.

Regimes:
  1. n_agents < 50  -> encoder, MLP, optimal CBS
  2. n_agents >= 50 -> encoder, MLP (no optimal)
  3. is_shape only  -> encoder, MLP

Optimal stats are restricted to rows with cbs_status == "OPTIMAL" so the
length is actually valid.

Before any summaries are computed, the 3 worst rows (highest mlp_length —
the catastrophic MLP failures that dominate the data) are dropped globally.

NOTE: results.csv does not record an MLP wall time, so MLP computation
time is reported as N/A.
"""

import argparse
import pandas as pd

WORST_K = 3
OUTLIER_COL = "mlp_length"


def fmt(x):
    return "N/A" if pd.isna(x) else f"{x:.4f}"


def encoder_stats(df):
    return {
        "n": len(df),
        "mean_len": df["length"].mean(),
        "mean_collisions": df["collisions"].mean(),
        "mean_time_s": df["sim_wall_time_s"].mean(),
    }


def mlp_stats(df):
    return {
        "n": len(df),
        "mean_len": df["mlp_length"].mean(),
        "mean_collisions": df["mlp_collisions"].mean(),
        "mean_time_s": float("nan"),  # not recorded in CSV
    }


def optimal_stats(df):
    sub = df[df["cbs_status"] == "OPTIMAL"]
    return {
        "n": len(sub),
        "mean_len": sub["optimal_length"].mean(),
        "mean_time_s": sub["optimal_wall_time_s"].mean(),
    }


def print_block(title, df, include_optimal):
    print(f"\n=== {title} (rows={len(df)}) ===")
    if len(df) == 0:
        print("  (no rows)")
        return

    enc = encoder_stats(df)
    mlp = mlp_stats(df)
    print(f"  Encoder model (n={enc['n']}):")
    print(f"    mean length         : {fmt(enc['mean_len'])}")
    print(f"    mean collisions     : {fmt(enc['mean_collisions'])}")
    print(f"    mean wall time (s)  : {fmt(enc['mean_time_s'])}")

    print(f"  MLP model (n={mlp['n']}):")
    print(f"    mean length         : {fmt(mlp['mean_len'])}")
    print(f"    mean collisions     : {fmt(mlp['mean_collisions'])}")
    print(f"    mean wall time (s)  : {fmt(mlp['mean_time_s'])}  (not recorded in CSV)")

    if include_optimal:
        opt = optimal_stats(df)
        print(f"  Optimal CBS (n={opt['n']}, OPTIMAL only):")
        print(f"    mean length         : {fmt(opt['mean_len'])}")
        print(f"    mean wall time (s)  : {fmt(opt['mean_time_s'])}")


def drop_worst(df, k, col):
    """Drop the k rows with the largest value in `col`."""
    if len(df) <= k:
        return df, df.iloc[0:0]
    worst_idx = df[col].nlargest(k).index
    dropped = df.loc[worst_idx]
    kept = df.drop(worst_idx)
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="results.csv",
                        help="Path to results.csv (default: results.csv)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Coerce numerics (TIMEOUT rows may have blank optimal_length)
    numeric_cols = [
        "n_agents", "length", "collisions", "sim_wall_time_s",
        "optimal_length", "optimal_wall_time_s",
        "mlp_length", "mlp_collisions",
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Normalize is_shape to bool
    df["is_shape"] = df["is_shape"].astype(str).str.strip().str.lower().eq("true")

    # Global outlier removal: drop the WORST_K rows by OUTLIER_COL (largest values).
    df, dropped = drop_worst(df, WORST_K, OUTLIER_COL)
    print(f"Dropped {len(dropped)} worst rows by {OUTLIER_COL} "
          f"(episodes={list(dropped['episode'])}, "
          f"values={[round(v, 1) for v in dropped[OUTLIER_COL].tolist()]})")
    print(f"Remaining rows: {len(df)}")

    print_block("n_agents < 50", df[df["n_agents"] < 50], include_optimal=True)
    print_block("n_agents >= 50", df[df["n_agents"] >= 50], include_optimal=False)
    print_block("shape simulations only (is_shape=True)",
                df[df["is_shape"]], include_optimal=False)


if __name__ == "__main__":
    main()
