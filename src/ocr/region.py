from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class TextRegion:
    id: int
    text: str
    bbox: Tuple[int, int, int, int]
    confidence: float