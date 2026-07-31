from abc import ABC, abstractmethod
from typing import List
from src.ocr.region import TextRegion


class SensitivityClassifier(ABC):
    @abstractmethod
    async def classify(self, regions: List[TextRegion], rules: List[str]) -> List[int]:
        pass