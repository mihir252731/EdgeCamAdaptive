# control/rl_controller.py
# Runtime RL controller: loads a trained DQN to choose CONFIG index.
# State s_t = [brightness_mean, motion_mag, edge_density, n_boxes, ewma_ms, dt_ms_prev, cur_idx]
# Action a_t = index into CONFIGS
# Q(s,a) approximated by a small MLP.

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch  # [RED] PyTorch — https://pytorch.org/docs/
import torch.nn as nn  # [RED]

STATE_DIM = 7  # [b_mean, motion, edge, n_boxes, ewma, dt_prev, cur_idx]


class QNet(nn.Module):
    def __init__(self, in_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions)
        )

    def forward(self, x):
        return self.net(x)


class RLController:
    """
    A stateless-at-decision DQN policy:
      - At time t, we build s_t from *previous* frame stats (feats_prev, ewma_t, dt_prev, cur_idx_prev).
      - We output action a_t = next config index.
    We keep the last seen (feats_prev, dt_prev, cur_idx_prev) in the controller between steps.
    """
    def __init__(self,
                 CONFIGS: List[Tuple[str, int]],
                 model_path: str | Path,
                 epsilon: float = 0.0,   # 0 => greedy deployment
                 device: Optional[str] = None):
        self.configs = CONFIGS
        self.n_actions = len(CONFIGS)
        self.epsilon = float(epsilon)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.q = QNet(STATE_DIM, self.n_actions).to(self.device)
        self.model_path = Path(model_path)
        self.loaded = False
        self._safe_load()

        # last observed stuff (used to construct s_t at the next step)
        self._last_feats: Optional[Dict[str, float]] = None
        self._last_dt: Optional[float] = None
        self._last_idx: Optional[int] = None

    def _safe_load(self):
        if self.model_path.exists():
            state = torch.load(self.model_path, map_location=self.device)  # [RED]
            self.q.load_state_dict(state, strict=True)
            self.q.eval()
            self.loaded = True
        else:
            # Not fatal: you can still instantiate, but step() will fallback to a safe action
            self.loaded = False

    def _build_state(self, ewma_ms: float) -> np.ndarray:
        """
        Build s_t from the *last* observed frame + current ewma.
        If we miss anything (first frame), use safe defaults.
        """
        b = float(self._last_feats.get("brightness_mean", 0.0)) if self._last_feats else 0.0
        m = float(self._last_feats.get("motion_mag", 0.0)) if self._last_feats else 0.0
        e = float(self._last_feats.get("edge_density", 0.0)) if self._last_feats else 0.0
        nb = float(self._last_feats.get("n_boxes", 0.0)) if self._last_feats else 0.0
        dt_prev = float(self._last_dt if self._last_dt is not None else ewma_ms)
        cur_idx = float(self._last_idx if self._last_idx is not None else (self.n_actions // 2))

        return np.array([b, m, e, nb, float(ewma_ms), dt_prev, cur_idx], dtype=np.float32)

    def step(self, ewma_ms: float) -> Tuple[str, int]:
        """
        Decide the *next* (tier, imgsz) using DQN policy on state s_t built from last observation.
        """
        # If model missing, default to a middle config for stability.
        if not self.loaded:
            mid = max(0, min(self.n_actions - 1, self.n_actions // 2))
            return self.configs[mid]

        s = self._build_state(ewma_ms)
        with torch.no_grad():
            x = torch.tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.q(x)  # [1, n_actions]
            if np.random.rand() < self.epsilon:
                a = int(np.random.randint(0, self.n_actions))
            else:
                a = int(torch.argmax(qvals, dim=1).item())
        a = max(0, min(self.n_actions - 1, a))
        return self.configs[a]

    def update_last(self, feats: Dict[str, float], dt_ms: float, cur_idx: int):
        """
        Call this *after* each frame to update the info used for the next decision.
        """
        self._last_feats = dict(feats)
        self._last_dt = float(dt_ms)
        self._last_idx = int(cur_idx)
