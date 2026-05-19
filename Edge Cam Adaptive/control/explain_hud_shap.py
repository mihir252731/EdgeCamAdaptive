# control/explain_hud_shap.py
# Lightweight SHAP wrapper that explains per-frame selector decisions.
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

def _safe_import_shap():
    try:
        import shap  # type: ignore
        return shap
    except Exception:
        return None

import joblib
import numpy as np

FEATURE_NAMES = [
    "brightness_mean", "motion_mag", "edge_density",
    "n_boxes", "ewma_ms", "dt_ms", "cur_idx"
]

class ExplainHUDSHAP:
    """
    Computes a tiny, per-frame SHAP summary string like:
      'Explain: motion↓ brightness↑'
    Works with tree-based classifiers (RandomForest, XGBoost, etc).
    """

    def __init__(self, model_path: Path | str):
        self.model_path = Path(model_path)
        self.model = None
        self.shap = _safe_import_shap()
        self.explainer = None
        self._load()

    def _load(self):
        if not self.model_path.exists():
            return
        try:
            self.model = joblib.load(self.model_path)
        except Exception:
            self.model = None
            return

        if self.shap is None or self.model is None:
            return

        # TreeExplainer is fast and stable for RF/XGB
        try:
            self.explainer = self.shap.TreeExplainer(self.model)
        except Exception:
            # Fallback to generic Explainer
            try:
                self.explainer = self.shap.Explainer(self.model)
            except Exception:
                self.explainer = None

    def ready(self) -> bool:
        return self.model is not None and self.explainer is not None

    # inside ExplainHUDSHAP class
    def describe_frame(self, feature_vec):
        """
        Returns a short 1-line description like:
        "Explain: brightness↑, motion↓"
        If SHAP model or dependencies are unavailable, returns "".
        """
        try:
            if self.explainer is None or self.model is None:
                return ""
        # SHAP values shape: (n_features,)
            shap_vals = self.explainer.shap_values([feature_vec])[0]
            names = ["bright", "motion", "edges", "nbox", "ewma", "dt", "idx"]
            pairs = list(zip(names, shap_vals))
        # absolute impact, top-2
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)
            top = pairs[:2]
            pretty = []
            for name, val in top:
                arrow = "↑" if val >= 0 else "↓"
                pretty.append(f"{name}{arrow}")
            return "Explain: " + ", ".join(pretty)
        except Exception:
            return ""


    # Kept for API compatibility with earlier calls
    def describe_top(self) -> str:
        return ""
