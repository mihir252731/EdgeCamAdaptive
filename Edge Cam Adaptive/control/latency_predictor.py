# control/latency_predictor.py
# Robust latency predictor utilities:
#  - LatencyDatasetBuilder: builds a supervised table from mixed-format logs
#  - LatencyRegressor: trains/loads a RandomForest regressor and predicts next-frame latency

from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import pandas as pd  # [RED] pandas — https://pandas.pydata.org/
import numpy as np
import joblib  # [RED] joblib — https://joblib.readthedocs.io/
from sklearn.ensemble import RandomForestRegressor  # [RED] scikit-learn — https://scikit-learn.org/

# -------------------------------------------------------------------------
# Supervised learning layout:
#   FEATURES: brightness_mean, motion_mag, edge_density, n_boxes, ewma_ms, dt_ms_prev, cur_idx
#   TARGET  : dt_ms_next
# These features are computed from the augmented runtime CSV your app writes.
# -------------------------------------------------------------------------

FEATURE_COLS: List[str] = [
    "brightness_mean", "motion_mag", "edge_density",
    "n_boxes", "ewma_ms", "dt_ms_prev", "cur_idx"
]
TARGET_COL: str = "dt_ms_next"


class LatencyDatasetBuilder:
    """
    Build a clean supervised table from a *mixed-format* CSV log.

    Your logs may contain two formats:
      - OLD (5 cols):  ewma_ms, dt_ms, n_boxes, cur_idx, next_idx
      - NEW (8 cols):  brightness_mean, motion_mag, edge_density, n_boxes, ewma_ms, dt_ms, cur_idx, dt_pred_next

    This loader **keeps only NEW 8-column rows** and discards any 5-col legacy rows,
    then constructs supervised pairs: X_t -> y_{t+1} and dt_ms_prev = dt_{t-1}.
    """

    _NEW8_HEADER = [
        "brightness_mean", "motion_mag", "edge_density",
        "n_boxes", "ewma_ms", "dt_ms", "cur_idx", "dt_pred_next"
    ]

    def build(self, csv_path: Path) -> pd.DataFrame:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Log not found: {csv_path}")

        rows_8: List[List[str]] = []

        with csv_path.open("r", encoding="utf-8") as f:
            # read and ignore header (may be 5 or 8 columns)
            _ = f.readline()
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                # keep only 8+ column lines (new augmented rows)
                if len(parts) >= 8:
                    rows_8.append(parts[:8])

        if not rows_8:
            raise ValueError(
                "No 8-column rows found. "
                "Run 'python run_realtime.py' once with the updated logger to generate augmented logs."
            )

        # Build DataFrame for the 8-col format
        df = pd.DataFrame(rows_8, columns=self._NEW8_HEADER)

        # Coerce numeric types (ignore dt_pred_next)
        num_cols = ["brightness_mean", "motion_mag", "edge_density",
                    "n_boxes", "ewma_ms", "dt_ms", "cur_idx"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # Basic cleanup
        df = df.dropna(subset=["dt_ms"]).reset_index(drop=True)
        # Optional integer casting (nullable to tolerate any stray NaNs)
        df["n_boxes"] = df["n_boxes"].astype("Int64")
        df["cur_idx"] = df["cur_idx"].astype("Int64")

        # Supervised shifting:
        #  target y_{t+1} = next frame's dt_ms
        #  feature dt_ms_prev = previous frame's dt_ms
        df["dt_ms_next"] = df["dt_ms"].shift(-1)
        df["dt_ms_prev"] = df["dt_ms"].shift(1)

        # Drop rows where we can't form the supervised pair
        df = df.dropna(subset=["dt_ms_next", "dt_ms_prev"]).reset_index(drop=True)

        # Final table with explicit dtypes
        table = df[[
            "brightness_mean", "motion_mag", "edge_density",
            "n_boxes", "ewma_ms", "dt_ms_prev", "cur_idx", "dt_ms_next"
        ]].copy()

        # Ensure float features for sklearn
        for c in ["brightness_mean", "motion_mag", "edge_density", "ewma_ms", "dt_ms_prev"]:
            table[c] = table[c].astype(float)
        table["n_boxes"] = table["n_boxes"].astype(int)
        table["cur_idx"] = table["cur_idx"].astype(int)
        table["dt_ms_next"] = table["dt_ms_next"].astype(float)

        return table


class LatencyRegressor:
    """
    Wrapper for a scikit-learn regressor to predict next-frame latency.
    Default model: RandomForestRegressor (fast, robust, non-parametric).
    """

    def __init__(self, model_path: Path, model: RandomForestRegressor | None = None):
        self.model_path = Path(model_path)
        self.model = model

    # ----------------- Training -----------------
    def train(self, table: pd.DataFrame) -> RandomForestRegressor:
        X = table[FEATURE_COLS].values
        y = table[TARGET_COL].values

        rf = RandomForestRegressor(
            n_estimators=120,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        )  # [RED] sklearn.ensemble.RandomForestRegressor docs: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
        rf.fit(X, y)

        self.model = rf
        joblib.dump(rf, self.model_path)  # [RED] joblib.dump
        return rf

    # ----------------- I/O -----------------
    def load(self) -> RandomForestRegressor:
        self.model = joblib.load(self.model_path)  # [RED] joblib.load
        return self.model

    # ----------------- Inference -----------------
    def predict(self, feats: Dict[str, float], ewma_ms: float, dt_ms_prev: float, cur_idx: int) -> float:
        """
        Arguments:
            feats     : dict with keys brightness_mean, motion_mag, edge_density, n_boxes
            ewma_ms   : smoothed latency (EWMA) at time t
            dt_ms_prev: previous frame latency (t-1)
            cur_idx   : current (tier,imgsz) index in CONFIGS

        Returns:
            Predicted next-frame latency (float milliseconds).
        """
        if self.model is None:
            # Try to lazy-load if not already loaded
            if self.model_path.exists():
                self.load()
            else:
                raise RuntimeError("LatencyRegressor has no model loaded and model_path does not exist.")

        x = np.array([[
            float(feats["brightness_mean"]),
            float(feats["motion_mag"]),
            float(feats["edge_density"]),
            float(feats["n_boxes"]),
            float(ewma_ms),
            float(dt_ms_prev),
            int(cur_idx),
        ]], dtype=float)

        pred = float(self.model.predict(x)[0])
        return pred
