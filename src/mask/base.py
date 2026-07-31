from abc import ABC, abstractmethod
import numpy as np
from typing import List
from src.ocr.region import TextRegion


class MaskRenderer(ABC):
    @abstractmethod
    def render(self, frame: np.ndarray, regions: List[TextRegion]) -> np.ndarray:
        pass