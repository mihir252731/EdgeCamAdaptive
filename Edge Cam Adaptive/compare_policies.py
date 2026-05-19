# compare_policies.py
# Usage:
#   python compare_policies.py <run1.csv> <run2.csv> [<run3.csv> ...]
#
# The script:
#  - robustly parses your per-frame logs (8 or 9+ columns)
#  - prints side-by-side metrics (mean/median/p95, target-hit rate)
#  - shows offload fractions if present
#  - shows config index distribution
#  - saves: logs/compare_latency_hist.png, logs/compare_latency_cdf.png, logs/compare_offload_bars.png

import sys, csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TARGET_MS = 33.3
OUT_DIR = Path("logs")
OUT_DIR.mkdir(exist_ok=True)

def to_float(x):
    try: return float(x)
    except: return None

def to_int(x):
    try: return int(float(x))
    except: return None

def load_one(csv_path: Path, policy_name: str) -> pd.DataFrame:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        _ = next(r, None)  # header if present
        for line in r:
            if not line: continue
            if len(line) < 8:  # need at least 8 columns (augmented log)
                continue
            # Common columns (augmented logger)
            bmean, mmag, edens, nboxes, ewma, dt_ms, cur_idx, dt_pred = [x.strip() for x in line[:8]]
            # Optional 9th col = off_place
            off_place = line[8].strip().lower() if len(line) >= 9 and line[8].strip() else None

            rows.append({
                "policy": policy_name,
                "brightness_mean": to_float(bmean),
                "motion_mag": to_float(mmag),
                "edge_density": to_float(edens),
                "n_boxes": to_int(nboxes),
                "ewma_ms": to_float(ewma),
                "dt_ms": to_float(dt_ms),
                "cur_idx": to_int(cur_idx),
                "dt_pred_next": to_float(dt_pred) if dt_pred not in ("", None) else None,
                "off_place": off_place if off_place else "unknown"
            })
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["dt_ms"]).reset_index(drop=True)
    return df

def metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("policy", sort=False)
    def p95(x): return np.percentile(x, 95)
    def hit_rate(x): return float(np.mean(np.array(x) <= TARGET_MS)) * 100.0

    out = pd.DataFrame({
        "frames": grp["dt_ms"].count(),
        "mean_ms": grp["dt_ms"].mean(),
        "median_ms": grp["dt_ms"].median(),
        "p95_ms": grp["dt_ms"].apply(p95),
        "target_hit_%": grp["dt_ms"].apply(hit_rate),
    })
    return out.round(2)

def offload_table(df: pd.DataFrame) -> pd.DataFrame:
    # Only meaningful if off_place exists
    if "off_place" not in df.columns:
        return pd.DataFrame()
    frac = (df.groupby("policy")["off_place"]
              .value_counts(normalize=True)
              .rename("proportion")
              .mul(100.0)
              .round(1)
              .unstack(fill_value=0.0))
    return frac

def config_table(df: pd.DataFrame) -> pd.DataFrame:
    if "cur_idx" not in df.columns:
        return pd.DataFrame()
    dist = (df.groupby("policy")["cur_idx"]
              .value_counts(normalize=True)
              .rename("fraction")
              .mul(100.0)
              .round(1)
              .unstack(fill_value=0.0))
    # sort columns numerically
    return dist.reindex(sorted(dist.columns), axis=1)

def plot_latency_hist(df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(8,5))
    for name, sub in df.groupby("policy", sort=False):
        plt.hist(sub["dt_ms"], bins=60, alpha=0.5, label=name, density=True)
    plt.axvline(TARGET_MS, linestyle="--")
    plt.xlabel("Latency dt_ms")
    plt.ylabel("Density")
    plt.title("Latency Histogram by Policy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_latency_cdf(df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(8,5))
    for name, sub in df.groupby("policy", sort=False):
        x = np.sort(sub["dt_ms"].values)
        y = np.linspace(0,1,len(x))
        plt.plot(x, y, label=name, linewidth=2)
    plt.axvline(TARGET_MS, linestyle="--")
    plt.xlabel("Latency dt_ms")
    plt.ylabel("CDF")
    plt.title("Latency CDF by Policy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_offload_bars(df: pd.DataFrame, out_path: Path):
    if "off_place" not in df.columns:
        return
    frac = (df.groupby("policy")["off_place"]
              .value_counts(normalize=True)
              .rename("prop")
              .unstack(fill_value=0.0))
    # Order categories consistently if present
    for col in ["local", "fog", "cloud", "unknown"]:
        if col not in frac.columns:
            frac[col] = 0.0
    frac = frac[["local", "fog", "cloud", "unknown"]]

    ax = frac.plot(kind="bar", stacked=True, figsize=(8,5))
    plt.gca().yaxis.set_major_formatter(lambda x, pos: f"{x*100:.0f}%")
    plt.title("Offload Fractions by Policy")
    plt.ylabel("Proportion")
    plt.xlabel("Policy")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_policies.py <run1.csv> <run2.csv> [run3.csv ...]")
        sys.exit(1)

    all_dfs = []
    for p in sys.argv[1:]:
        path = Path(p)
        name = path.stem  # e.g., controller_train_adaptive_selector_20251023_221634
        # make a shorter label
        if "selector" in name: label = "Selector"
        elif "adaptive_rl" in name or "rl" in name: label = "RL"
        elif "learned" in name: label = "Learned"
        elif "frozen" in name: label = "Frozen"
        else: label = name
        df = load_one(path, label)
        all_dfs.append(df)

    df_all = pd.concat(all_dfs, ignore_index=True)

    # === Print tables ===
    print("\n=== Latency Metrics (≤33.3ms target) ===")
    print(metrics_table(df_all))

    off_tab = offload_table(df_all)
    if not off_tab.empty:
        print("\n=== Offload Fractions (%) ===")
        print(off_tab)

    cfg_tab = config_table(df_all)
    if not cfg_tab.empty:
        print("\n=== Config Index Distribution (%) ===")
        print(cfg_tab)

    # === Plots ===
    plot_latency_hist(df_all, OUT_DIR / "compare_latency_hist.png")
    plot_latency_cdf(df_all, OUT_DIR / "compare_latency_cdf.png")
    plot_offload_bars(df_all, OUT_DIR / "compare_offload_bars.png")

    print("\nSaved plots:")
    print(f" - {OUT_DIR / 'compare_latency_hist.png'}")
    print(f" - {OUT_DIR / 'compare_latency_cdf.png'}")
    print(f" - {OUT_DIR / 'compare_offload_bars.png'}")

if __name__ == "__main__":
    main()
