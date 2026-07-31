from abc import ABC, abstractmethod
import numpy as np


class VirtualCameraSink(ABC):
    @abstractmethod
    def send(self, frame: np.ndarray) -> None:
        """Send a BGR/BGRA numpy frame to the virtual camera."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release the virtual camera."""
        raise NotImplementedError