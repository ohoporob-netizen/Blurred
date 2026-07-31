from abc import ABC, abstractmethod
from typing import List
from .region import TextRegion


class TextDetector(ABC):
    @abstractmethod
    def detect(self, frame) -> List[TextRegion]:
        pass