from typing import List
import pytesseract
import cv2
import numpy as np
from .base import TextDetector
from .region import TextRegion


class TesseractDetector(TextDetector):
    def __init__(self, lang: str = "eng", confidence_threshold: float = 60.0):
        self.lang = lang
        self.confidence_threshold = confidence_threshold
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    def detect(self, frame: np.ndarray) -> List[TextRegion]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        data = pytesseract.image_to_data(
            rgb,
            lang=self.lang,
            output_type=pytesseract.Output.DICT,
            config="--psm 6"
        )

        regions = []
        n_boxes = len(data["text"])
        region_id = 0

        for i in range(n_boxes):
            text = data["text"][i].strip()
            conf = int(data["conf"][i])

            if not text or conf < self.confidence_threshold:
                continue

            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]

            if w <= 0 or h <= 0:
                continue

            regions.append(TextRegion(
                id=region_id,
                text=text,
                bbox=(int(x), int(y), int(x + w), int(y + h)),
                confidence=float(conf) / 100.0
            ))
            region_id += 1

        return regions