import logging
import numpy as np
import cv2
import pyvirtualcam
from src.output.base import VirtualCameraSink

logger = logging.getLogger(__name__)


class UnityCaptureSink(VirtualCameraSink):
    """
    Broadcasts frames to a UnityCapture virtual camera device.
    UnityCapture DirectShow filter expects 32-bit BGRA on Windows.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 10,
    ):
        self.width = width
        self.height = height
        self.fps = fps

        # UnityCapture wants a 4-channel format. pyvirtualcam only exposes
        # RGBA (there is no BGRA member) — RGB/BGR causes green stripes in Meet.
        self.fmt = pyvirtualcam.PixelFormat.RGB

        logger.info(
            "Opening UnityCapture: %dx%d @ %dfps, fmt=%s",
            width, height, fps, self.fmt,
        )

        self.cam = pyvirtualcam.Camera(
            width=width,
            height=height,
            fps=fps,
            fmt=self.fmt,
            backend="obs",
        )

        logger.info("UnityCapture active: %s", self.cam.device)

    def send(self, frame: np.ndarray) -> None:
        if frame is None:
            return

        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        # Ensure 4-channel RGBA output (pyvirtualcam's RGBA format expects
        # R,G,B,A byte order; OpenCV frames are natively BGR(A)).
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGBA)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        elif frame.shape[2] == 4:
            # Incoming frame is BGRA (OpenCV convention) — swap to RGBA.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)

        self.cam.send(frame)
        self.cam.sleep_until_next_frame()

    def close(self) -> None:
        self.cam.close()