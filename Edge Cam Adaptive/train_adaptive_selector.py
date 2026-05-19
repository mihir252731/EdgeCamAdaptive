# train_adaptive_selector.py
# Train a supervised classifier to choose the next CONFIG index (action)
# using your augmented 8-col log + the latency predictor (to estimate cost of each action).
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd  # [RED]
import yaml  # [RED]
import joblib  # [RED]
from sklearn.ensemble import RandomForestClassifier  # [RED] https://scikit-learn.org/
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ------------------------------- Config -------------------------------
CFG_YAML = Path("configs/default.yaml")
# Use whichever augmented log you produced (learned/rule/rl/selector). Must be 8-col format.
LOG = Path("logs/controller_train_adaptive_learned.csv")

LAT_PRED_PATH = Path("logs/latency_predictor_rf.joblib")
CLF_OUT = Path("logs/adaptive_selector_rf.joblib")

TARGET_MS = 33.3
SWITCH_PENALTY = 0.15     # penalize config thrashing
OVER_PENALTY = 1.0        # weight on over-budget latency (normalized by TARGET_MS)

# Speed/robustness knobs
DOWNSAMPLE = 1            # keep every kth row (>=1). Use 2 or 3 for very large logs.
MAX_SAMPLES = None        # set e.g. 50000 to cap; None = no cap
RF_TREES = 80             # fewer trees => faster; 80 is a good speed/accuracy tradeoff
RF_DEPTH = 14             # shallower trees => faster fit
TEST_SIZE = 0.2           # 80/20 split for validation
RANDOM_STATE = 42

# ----------------------------- Load CONFIGS ---------------------------
with CFG_YAML.open("r") as f:
    cfg = yaml.safe_load(f)
CONFIGS: List[Tuple[str, int]] = [(t, int(s)) for t, s in cfg["configs"]]
N_ACTIONS = len(CONFIGS)
print(f"[INFO] CONFIGS: {CONFIGS}  (N_ACTIONS={N_ACTIONS})")

# ------------------------ Load latency predictor ----------------------
if not LAT_PRED_PATH.exists():
    raise SystemExit(f"[ERROR] Missing {LAT_PRED_PATH}. Train it first: 'python train_latency_predictor.py'")
lat_pred = joblib.load(LAT_PRED_PATH)  # [RED]
print(f"[INFO] Loaded latency predictor: {LAT_PRED_PATH}")

# ------------------------ Load augmented log --------------------------
def load_augmented(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"[ERROR] Log not found: {csv_path}. Run 'python run_realtime.py' to generate it.")
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        _ = f.readline()  # header
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) >= 8:   # keep only NEW 8-col rows
                rows.append(parts[:8])
    if not rows:
        raise SystemExit("[ERROR] No augmented rows (8 columns) found. Run with the updated logger.")
    cols = ["brightness_mean","motion_mag","edge_density","n_boxes","ewma_ms","dt_ms","cur_idx","dt_pred_next"]
    df = pd.DataFrame(rows, columns=cols)

    for c in ["brightness_mean","motion_mag","edge_density","n_boxes","ewma_ms","dt_ms","cur_idx"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["dt_ms","cur_idx"]).reset_index(drop=True)
    df["n_boxes"] = df["n_boxes"].astype(int)
    df["cur_idx"] = df["cur_idx"].astype(int)
    return df

df = load_augmented(LOG)
print(f"[INFO] Raw augmented rows: {len(df)}")

# Optional downsampling/capping for speed
if DOWNSAMPLE and DOWNSAMPLE > 1:
    df = df.iloc[::DOWNSAMPLE].reset_index(drop=True)
    print(f"[INFO] After downsample x{DOWNSAMPLE}: {len(df)} rows")

if MAX_SAMPLES is not None and len(df) > MAX_SAMPLES:
    df = df.iloc[:MAX_SAMPLES].reset_index(drop=True)
    print(f"[INFO] Capped to MAX_SAMPLES={MAX_SAMPLES}: {len(df)} rows")

# We need dt_{t-1} => shift by 1; last row can't form (t+1), so drop final later
dt_prev = np.r_[df["dt_ms"].values[0], df["dt_ms"].values[:-1]]  # dt_{t-1}
state_mat = np.stack([
    df["brightness_mean"].values.astype(float),
    df["motion_mag"].values.astype(float),
    df["edge_density"].values.astype(float),
    df["n_boxes"].values.astype(float),
    df["ewma_ms"].values.astype(float),
    dt_prev.astype(float),
    df["cur_idx"].values.astype(float)  # cur_idx_prev in the state
], axis=1)

# Drop the last row (no t+1 target) to keep sequences aligned
state_mat = state_mat[:-1, :]
df = df.iloc[:-1].reset_index(drop=True)

num_samples = len(df)
print(f"[INFO] Usable samples for labeling: {num_samples}")

if num_samples < 20:
    raise SystemExit("[ERROR] Not enough samples to train. Run the app longer to collect more data.")

# ---------------- Vectorized labeling via latency predictor -----------
# We need to estimate the cost for each ACTION (CONFIG index) at each time step.
# The latency predictor expects 7 features in order:
#   [brightness_mean, motion_mag, edge_density, n_boxes, ewma_ms, dt_ms_prev, cur_idx]
# We'll feed the same 6 features and vary 'cur_idx' with each action index.

X_base = state_mat[:, :6]             # shape: [M, 6]
cur_idx_prev = state_mat[:, 6]        # not used in prediction input; used for switch penalty

# Build a full matrix of shape [M*N_ACTIONS, 7] by repeating X_base and appending action idx
M = X_base.shape[0]
all_preds = np.zeros((M, N_ACTIONS), dtype=np.float64)

# Batch predict per action (fast)
for a in range(N_ACTIONS):
    cur_idx_col = np.full((M, 1), float(a), dtype=np.float64)
    X_a = np.concatenate([X_base, cur_idx_col], axis=1)  # [M,7]
    # [RED] sklearn regressor API
    dt_hat_a = lat_pred.predict(X_a)  # vectorized predict for this action
    all_preds[:, a] = dt_hat_a

# Compute vectorized costs for each action
over = np.maximum(0.0, all_preds - TARGET_MS) / TARGET_MS            # [M, N_ACTIONS]
switch = (np.arange(N_ACTIONS)[None, :] != cur_idx_prev[:, None]).astype(np.float64)  # [M, N_ACTIONS]
costs = OVER_PENALTY * over + SWITCH_PENALTY * switch                # [M, N_ACTIONS]

# Best action = argmin cost per row
best_actions = np.argmin(costs, axis=1).astype(int)                  # [M]

# ----------------- Build supervised dataset (X, y) -------------------
# Features are exactly the state we defined; Labels are best_actions
X = state_mat.copy()
y = best_actions.copy()

print(f"[INFO] Labeled samples: {len(X)} | actions={N_ACTIONS}")
# Optional: class balance report
unique, counts = np.unique(y, return_counts=True)
balance = ", ".join([f"{u}:{c}" for u, c in zip(unique, counts)])
print(f"[INFO] Label distribution -> {balance}")

# ----------------- Train/Val split & training ------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y if len(unique) > 1 else None
)

clf = RandomForestClassifier(
    n_estimators=RF_TREES,
    max_depth=RF_DEPTH,
    random_state=RANDOM_STATE,
    n_jobs=-1
)  # [RED]
clf.fit(X_train, y_train)

# ----------------- Eval & save ---------------------------------------
y_hat = clf.predict(X_val)
acc = accuracy_score(y_val, y_hat)
print(f"[RESULT] Validation accuracy: {acc:.3f}  (RF_trees={RF_TREES}, depth={RF_DEPTH})")

joblib.dump(clf, CLF_OUT)  # [RED]
print(f"[OK] Saved adaptive selector to: {CLF_OUT}")
