import cv2
import numpy as np
from typing import List
from src.ocr.region import TextRegion
from .base import MaskRenderer


class BlurRenderer(MaskRenderer):
    def __init__(self, kernel_size: int = 25, mode: str = "blur"):
        self.kernel_size = kernel_size
        self.mode = mode

    def render(self, frame: np.ndarray, regions: List[TextRegion]) -> np.ndarray:
        out = frame.copy()
        for r in regions:
            x1, y1, x2, y2 = r.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            roi = out[y1:y2, x1:x2]

            if self.mode == "blur":
                roi = cv2.GaussianBlur(roi, (self.kernel_size, self.kernel_size), 0)
            elif self.mode == "pixelate":
                h, w = roi.shape[:2]
                small = cv2.resize(roi, (max(1, w // 10), max(1, h // 10)), interpolation=cv2.INTER_LINEAR)
                roi = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            elif self.mode == "black":
                roi[:] = (0, 0, 0)

            out[y1:y2, x1:x2] = roi
        return out