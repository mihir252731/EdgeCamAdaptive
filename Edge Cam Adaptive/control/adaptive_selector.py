# control/adaptive_selector.py
# ML-based configuration selector (supervised). Predicts best CONFIG index each frame.
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import joblib  # [RED] joblib — https://joblib.readthedocs.io/

STATE_COLS = ["brightness_mean","motion_mag","edge_density",
              "n_boxes","ewma_ms","dt_ms_prev","cur_idx_prev"]

class AdaptiveSelector:
    """
    Loads a scikit-learn classifier that maps state -> best action (config index).
    If classifier is missing or errors, optionally falls back to a rule or mid config.
    """
    def __init__(self,
                 CONFIGS: List[Tuple[str,int]],
                 clf_path: str | Path,
                 fallback_mid: bool = True):
        self.configs = CONFIGS
        self.n_actions = len(CONFIGS)
        self.clf_path = Path(clf_path)
        self.fallback_mid = fallback_mid
        self.clf = None
        self._safe_load()

        # Keep last index as part of the state (cur_idx_prev)
        self._last_idx: Optional[int] = None

    def _safe_load(self):
        if self.clf_path.exists():
            self.clf = joblib.load(self.clf_path)  # [RED]
        else:
            self.clf = None

    def choose(self, feats: Dict[str,float], ewma_ms: float, dt_ms_prev: float) -> Tuple[str,int]:
        """
        Build state and predict best CONFIG index.
        If no model available, return a stable mid config (or last seen).
        """
        if self.clf is None:
            if self.fallback_mid:
                mid = max(0, min(self.n_actions-1, self.n_actions//2))
                return self.configs[mid]
            # defensive: if no mid
            return self.configs[0]

        cur_idx_prev = float(self._last_idx if self._last_idx is not None else (self.n_actions//2))
        x = np.array([[
            float(feats["brightness_mean"]),
            float(feats["motion_mag"]),
            float(feats["edge_density"]),
            float(feats["n_boxes"]),
            float(ewma_ms),
            float(dt_ms_prev),
            cur_idx_prev
        ]], dtype=float)

        try:
            a = int(self.clf.predict(x)[0])  # [RED] sklearn classifier API
        except Exception:
            # robust fallback
            a = self.n_actions // 2
        a = max(0, min(self.n_actions-1, a))
        return self.configs[a]

    def update_last_idx(self, cur_idx: int):
        self._last_idx = int(cur_idx)
