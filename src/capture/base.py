from abc import ABC, abstractmethod
import numpy as np


class ScreenGrabber(ABC):
    @abstractmethod
    def grab(self) -> np.ndarray:
        pass

    @abstractmethod
    def close(self):
        pass