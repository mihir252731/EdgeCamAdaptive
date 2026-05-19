# control/controller.py
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class ControllerParams:
    target_ms: float = 33.3   # ~30 FPS
    delta_up: float = 5.0
    delta_down: float = 8.0
    min_hold_frames: int = 8  # hysteresis hold

class LAController:
    def __init__(self, configs: List[Tuple[str,int]], params:ControllerParams, acc_floor_map=None):
        self.p = params
        self.configs = configs
        self.idx = min(1, len(configs)-1)  # start mid config
        self.hold = 0
        self.acc_floor_map = acc_floor_map or {}  # optional: config->A_pred

    def step(self, ewma_ms: float):
        tier, imgsz = self.configs[self.idx]
        if self.hold > 0:
            self.hold -= 1
            return tier, imgsz

        if ewma_ms > self.p.target_ms + self.p.delta_up and self.idx > 0:
            self.idx -= 1  # decrease complexity
            self.hold = self.p.min_hold_frames
        elif ewma_ms < self.p.target_ms - self.p.delta_down and self.idx < len(self.configs)-1:
            # optional accuracy guard:
            nxt = self.configs[self.idx+1]
            ok = True
            if self.acc_floor_map:
                curA = self.acc_floor_map.get((tier,imgsz), 0.0)
                nxtA = self.acc_floor_map.get(tuple(nxt), 0.0)
                ok = (nxtA >= curA - 0.5)
            if ok:
                self.idx +=1
                self.hold = self.p.min_hold_frames
        return self.configs[self.idx]
