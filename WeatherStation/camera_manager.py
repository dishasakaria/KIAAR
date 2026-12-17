import logging
import time
import cv2

from config import CAMERA_NAME, TARGET_WIDTH, TARGET_HEIGHT

try:
    from pygrabber.dshow_graph import FilterGraph
except ImportError:
    FilterGraph = None


class CameraManager:

    def __init__(self):
        self.cap = None
        self.device_index = None
        self.last_width = None
        self.last_height = None

    def find_camera_index(self):

        if FilterGraph is None:
            raise RuntimeError("pygrabber is not installed")

        devices = FilterGraph().get_input_devices()

        logging.info("Camera devices found: %s", devices)

        for i, name in enumerate(devices):

            if CAMERA_NAME.lower() in name.lower():
                return i, name

        raise RuntimeError(
            f'Camera "{CAMERA_NAME}" not found. Devices: {devices}'
        )

    def open(self):

        self.close()

        index, name = self.find_camera_index()

        logging.info(
            "Opening camera: %s (index %s)",
            name,
            index
        )

        # DirectShow only
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open camera index {index} using DirectShow"
            )

        # Logitech BRIO works better with MJPEG at high resolutions
        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        # Request 4K
        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            TARGET_WIDTH
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            TARGET_HEIGHT
        )

        # Allow camera driver to initialize
        time.sleep(2)

        # Test frame
        ok, frame = cap.read()

        if not ok or frame is None:

            logging.warning(
                "4K frame failed. Retrying camera at 1920x1080..."
            )

            cap.release()

            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera index {index}"
                )

            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG")
            )

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

            time.sleep(2)

            ok, frame = cap.read()

            if not ok or frame is None:
                cap.release()
                raise RuntimeError(
                    "Logitech BRIO opened but no video frame was received"
                )

        self.cap = cap
        self.device_index = index

        h, w = frame.shape[:2]

        self.last_width = w
        self.last_height = h

        logging.info(
            "CAMERA READY | Logitech BRIO | index=%s | resolution=%sx%s",
            index,
            w,
            h
        )

    def read_frame(self):

        if self.cap is None or not self.cap.isOpened():
            self.open()

        ok, frame = self.cap.read()

        if not ok or frame is None:

            logging.warning(
                "Camera frame read failed; reconnecting..."
            )

            self.open()

            ok, frame = self.cap.read()

        if not ok or frame is None:
            raise RuntimeError(
                "Camera frame unavailable"
            )

        h, w = frame.shape[:2]

        if (w, h) != (
            self.last_width,
            self.last_height
        ):

            logging.info(
                "Actual delivered resolution: %sx%s",
                w,
                h
            )

            self.last_width = w
            self.last_height = h

        return frame, w, h

    def close(self):

        if self.cap is not None:

            try:
                self.cap.release()
            except Exception:
                pass

        self.cap = None
        self.device_index = None