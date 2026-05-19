# training/fit_scene_clusters.py
from pathlib import Path
import csv
import joblib
import numpy as np
from sklearn.cluster import KMeans

LOGS = Path("logs")
OUT = LOGS / "scene_kmeans.joblib"
K = 5  # number of scene types

def latest_csv():
    cands = sorted(LOGS.glob("controller_train_adaptive_selector_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None

def load_feats(csv_path):
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        hdr = f.readline()
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 8:
                continue
            try:
                b = float(parts[0]); m = float(parts[1]); e = float(parts[2]); n = float(parts[3])
                rows.append([b, m, e, n])
            except:
                continue
    return np.array(rows, dtype=float)

if __name__ == "__main__":
    csv_path = latest_csv()
    if not csv_path:
        raise SystemExit("No logs to fit clusters.")
    X = load_feats(csv_path)
    km = KMeans(n_clusters=K, random_state=42).fit(X)
    joblib.dump(km, OUT)
    print(f"Saved scene clusters to: {OUT}")
