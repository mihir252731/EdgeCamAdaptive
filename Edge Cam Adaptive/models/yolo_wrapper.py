from typing import List
import torch  # [RED] torch — https://pytorch.org/docs/stable/
from ultralytics import YOLO  # [RED] https://docs.ultralytics.com

class YoloTier:
    def __init__(self, tier='n', device: str | int | None = None):
        weights = {'n': 'yolov8n.pt', 's': 'yolov8s.pt', 'm': 'yolov8m.pt'}
        self.tier = tier
        self.model = YOLO(weights[tier])  # [RED]
        # pick device explicitly (prevents some None-return issues)
        if device is None:
            device = 0 if torch.cuda.is_available() else 'cpu'
        self.device = device

    def infer(self, frame, imgsz=640, conf=0.25) -> List:
        # IMPORTANT: stream=False to get a list, not a generator
        res = self.model.predict(
            source=frame,
            imgsz=int(imgsz),
            conf=conf,
            verbose=False,
            stream=False,
            device=self.device  # [RED]
        )
        # Normalize to a list
        if res is None:
            return []
        if isinstance(res, list):
            return res
        return [res]
