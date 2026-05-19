# utils/feature_extractor.py
import numpy as np
import cv2  # [RED] OpenCV — https://docs.opencv.org/

class FeatureExtractor:
    """
    Lightweight, real-time features from frames:
      - brightness_mean: average grayscale intensity
      - motion_mag: mean absolute difference to previous frame
      - edge_density: fraction of edge pixels (Canny)
      - n_boxes: number of detections (provided by YOLO)
    """
    def __init__(self):
        self.prev_gray = None

    def compute(self, frame_bgr, n_boxes: int) -> dict:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)  # [RED]
        brightness_mean = float(np.mean(gray))

        # Motion vs previous frame (robust to first-frame None)
        if self.prev_gray is None:
            motion_mag = 0.0
        else:
            diff = cv2.absdiff(gray, self.prev_gray)  # [RED]
            motion_mag = float(np.mean(diff))
        self.prev_gray = gray

        # Edge density
        edges = cv2.Canny(gray, 80, 160)  # [RED]
        edge_density = float(np.mean(edges > 0))

        return {
            "brightness_mean": brightness_mean,
            "motion_mag": motion_mag,
            "edge_density": edge_density,
            "n_boxes": int(n_boxes),
        }
