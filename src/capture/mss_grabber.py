import mss
import numpy as np
import cv2
from .base import ScreenGrabber


class MSSGrabber(ScreenGrabber):
    def __init__(self, monitor_index: int = 1):
        self.sct = mss.mss()
        self.monitor = self.sct.monitors[monitor_index]

    def grab(self) -> np.ndarray:
        screenshot = self.sct.grab(self.monitor)
        return cv2.cvtColor(np.array(screenshot), cv2.COLOR_BGRA2BGR)

    def close(self):
        self.sct.close()