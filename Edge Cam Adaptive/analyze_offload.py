# analyze_offload.py
# Robust analyzer that:
# - Auto-picks the latest controller_train_adaptive_selector_*.csv in logs/
# - Or accepts a CSV path via CLI: python analyze_offload.py logs\myfile.csv
# - Handles both 8-col (no off_place) and 9-col (with off_place) rows safely

import sys, csv
from pathlib import Path
import pandas as pd

def pick_log_from_args_or_latest() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if not p.exists():
            raise SystemExit(f"File not found: {p}")
        return p

    logs = Path("logs")
    if not logs.exists():
        raise SystemExit("Missing 'logs' directory. Run the app first.")

    # prefer timestamped files first; fallback to old fixed name if needed
    cands = sorted(
        logs.glob("controller_train_adaptive_selector_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        fixed = logs / "controller_train_adaptive_selector.csv"
        if fixed.exists():
            return fixed
        raise SystemExit("No matching CSV in logs/. Run the app to generate one.")
    return cands[0]

def to_float(x):
    try:
        return float(x)
    except Exception:
        return None

def to_int(x):
    try:
        return int(float(x))
    except Exception:
        return None

def load_csv_robust(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        _ = next(r, None)  # skip header if present
        for line in r:
            if not line:
                continue
            # Accept 8 or 9 columns; ignore longer malformed lines
            if len(line) < 8:
                continue
            bmean, mmag, edens, nboxes, ewma, dt_ms, cur_idx, dt_pred = [x.strip() for x in line[:8]]
            off_place = line[8].strip().lower() if len(line) >= 9 and line[8].strip() else "unknown"

            rows.append({
                "brightness_mean": to_float(bmean),
                "motion_mag":      to_float(mmag),
                "edge_density":    to_float(edens),
                "n_boxes":         to_int(nboxes),
                "ewma_ms":         to_float(ewma),
                "dt_ms":           to_float(dt_ms),
                "cur_idx":         to_int(cur_idx),
                "dt_pred_next":    to_float(dt_pred) if dt_pred not in ("", None) else None,
                "off_place":       off_place,
            })
    df = pd.DataFrame(rows)
    # keep only rows with valid latency
    df = df.dropna(subset=["dt_ms"]).copy()
    return df

def main():
    csv_path = pick_log_from_args_or_latest()
    print(f"\nAnalyzing: {csv_path}\n")

    df = load_csv_robust(csv_path)

    # If your prior logs had no off_place, they’ll show as 'unknown'.
    # To see *only* the new behavior, uncomment the next line to filter them out:
    # df = df[df["off_place"].isin(["local", "fog", "cloud"])]

    # Fractions
    frac = (df["off_place"]
            .value_counts(normalize=True)
            .rename("proportion")
            .sort_index()
            .round(3))
    print("--- Offload fractions ---")
    print(frac)

    # Averages
    print("\n--- Average dt_ms by off_place ---")
    print(df.groupby("off_place")["dt_ms"].mean().round(2))

    # Summary
    print("\n--- Summary ---")
    print(df.groupby("off_place")["dt_ms"].describe().round(2))

if __name__ == "__main__":
    main()
