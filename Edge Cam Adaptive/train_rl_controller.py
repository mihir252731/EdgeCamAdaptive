# train_rl_controller.py
# Offline DQN training using augmented per-frame logs (8-column rows).
# Builds transitions by treating action a_t := cur_idx_{t+1}, reward from dt_{t+1} vs target, and switch penalty.

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import math
import csv

import numpy as np
import pandas as pd  # [RED]
import torch  # [RED]
import torch.nn as nn  # [RED]
import torch.optim as optim  # [RED]

from control.rl_controller import QNet, STATE_DIM  # reuse the exact net shape

# --- Config ---
TARGET_MS = 33.3
SWITCH_PENALTY = 0.10  # penalty per config switch (t -> t+1)
GAMMA = 0.95
LR = 1e-3
BATCH = 256
EPOCHS = 30
MODEL_OUT = Path("logs/rl_policy.pt")
CSV_IN = Path("logs/controller_train_adaptive_learned.csv")  # any augmented 8-col run works
CFG_YAML = Path("configs/default.yaml")

# --- Helpers to read CONFIGS length ---
import yaml  # [RED]
with CFG_YAML.open("r") as f:
    cfg = yaml.safe_load(f)
CONFIGS: List[Tuple[str, int]] = [(t, int(s)) for t, s in cfg["configs"]]
N_ACTIONS = len(CONFIGS)

def load_augmented(csv_path: Path) -> pd.DataFrame:
    """
    Keep only new 8-column rows.
    Columns:
      brightness_mean, motion_mag, edge_density, n_boxes, ewma_ms, dt_ms, cur_idx, dt_pred_next
    """
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) >= 8:
                rows.append(parts[:8])
    if not rows:
        raise SystemExit("No augmented rows found. Run 'python run_realtime.py' once with the new logger.")

    cols = ["brightness_mean","motion_mag","edge_density","n_boxes","ewma_ms","dt_ms","cur_idx","dt_pred_next"]
    df = pd.DataFrame(rows, columns=cols)

    for c in ["brightness_mean","motion_mag","edge_density","n_boxes","ewma_ms","dt_ms","cur_idx"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["dt_ms","cur_idx"]).reset_index(drop=True)
    df["n_boxes"] = df["n_boxes"].astype(int)
    df["cur_idx"] = df["cur_idx"].astype(int)
    return df

def make_transitions(df: pd.DataFrame):
    """
    Build (s_t, a_t, r_t, s_{t+1}, done) from the sequence.
    We define:
      s_t = [b_t, m_t, e_t, boxes_t, ewma_t, dt_t-1, cur_idx_t]
      a_t = cur_idx_{t+1}  (what config we chose next)
      r_t = +1 if dt_{t+1} <= TARGET_MS else -(dt_{t+1}-TARGET_MS)/TARGET_MS, minus SWITCH_PENALTY if a switch
    """
    # Build dt_{t-1}
    dt_prev = df["dt_ms"].shift(1).fillna(df["dt_ms"].iloc[0]).values
    # actions: next cur_idx (where the controller went)
    a = df["cur_idx"].shift(-1).values
    # rewards based on next dt
    dt_next = df["dt_ms"].shift(-1).values

    # states t and t+1
    def state_at(i):
        return np.array([
            float(df["brightness_mean"].iloc[i]),
            float(df["motion_mag"].iloc[i]),
            float(df["edge_density"].iloc[i]),
            float(df["n_boxes"].iloc[i]),
            float(df["ewma_ms"].iloc[i]),
            float(dt_prev[i]),
            float(df["cur_idx"].iloc[i]),
        ], dtype=np.float32)

    S, A, R, S2, DONE = [], [], [], [], []
    n = len(df)
    for i in range(n - 1):
        s = state_at(i)
        s2 = state_at(i + 1)
        a_i = int(a[i])
        if math.isnan(dt_next[i]):  # guard
            continue
        # base reward: hit budget => +1, else negative proportional to miss
        miss = float(dt_next[i] - TARGET_MS)
        base = 1.0 if miss <= 0.0 else -(miss / TARGET_MS)
        # switch penalty
        switched = int(df["cur_idx"].iloc[i] != a_i)
        rew = base - SWITCH_PENALTY * switched

        S.append(s); A.append(a_i); R.append(rew); S2.append(s2); DONE.append(0.0)

    return np.stack(S), np.array(A, dtype=np.int64), np.array(R, dtype=np.float32), np.stack(S2), np.array(DONE, dtype=np.float32)

def train_dqn(S, A, R, S2, DONE, n_actions: int, out_path: Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q = QNet(STATE_DIM, n_actions).to(device)
    tgt = QNet(STATE_DIM, n_actions).to(device)
    tgt.load_state_dict(q.state_dict())

    opt = optim.Adam(q.parameters(), lr=LR)
    crit = nn.MSELoss()

    N = len(S)
    idxs = np.arange(N)
    for epoch in range(EPOCHS):
        np.random.shuffle(idxs)
        losses = []
        for start in range(0, N, BATCH):
            sel = idxs[start:start+BATCH]
            s = torch.tensor(S[sel], dtype=torch.float32, device=device)
            a = torch.tensor(A[sel], dtype=torch.long, device=device)
            r = torch.tensor(R[sel], dtype=torch.float32, device=device)
            s2 = torch.tensor(S2[sel], dtype=torch.float32, device=device)
            done = torch.tensor(DONE[sel], dtype=torch.float32, device=device)

            qsa = q(s).gather(1, a.view(-1,1)).squeeze(1)
            with torch.no_grad():
                max_next = tgt(s2).max(dim=1).values
                y = r + GAMMA * (1.0 - done) * max_next

            loss = crit(qsa, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())

        # soft target update
        tgt.load_state_dict(q.state_dict())
        print(f"epoch {epoch:02d} | loss {np.mean(losses):.4f}")

    torch.save(q.state_dict(), out_path)  # [RED]
    print(f"Saved RL policy to: {out_path}")

def main():
    if not CSV_IN.exists():
        raise SystemExit(f"Missing {CSV_IN}. Run 'python run_realtime.py' (learned or rule) to create it.")
    df = load_augmented(CSV_IN)
    S, A, R, S2, D = make_transitions(df)
    print(f"Transitions: {len(S)} | actions={N_ACTIONS}")
    train_dqn(S, A, R, S2, D, N_ACTIONS, MODEL_OUT)

if __name__ == "__main__":
    main()
