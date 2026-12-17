import cv2
import time
from pygrabber.dshow_graph import FilterGraph


class CameraManager:
    """
    Manages the Logitech BRIO camera on Windows.

    The camera is identified by its DirectShow device name
    instead of permanently assuming a camera index.
    """

    CAMERA_NAME = "Logitech BRIO"

    def __init__(self):
        self.camera_index = None
        self.cap = None

        # For now we use the maximum resolution
        # that our current OpenCV test successfully delivered.
        self.target_width = 1920
        self.target_height = 1080

    def find_camera(self):
        """Find Logitech BRIO through DirectShow."""

        graph = FilterGraph()
        devices = graph.get_input_devices()

        for index, device_name in enumerate(devices):
            print(f"Camera {index}: {device_name}")

            if self.CAMERA_NAME.lower() in device_name.lower():
                self.camera_index = index
                print(
                    f"Found {self.CAMERA_NAME} "
                    f"at camera index {index}"
                )
                return True

        print("Logitech BRIO was not found.")
        return False

    def open(self):
        """Find and open the BRIO."""

        if not self.find_camera():
            return False

        print("Opening Logitech BRIO...")

        self.cap = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not self.cap.isOpened():
            print("ERROR: Could not open Logitech BRIO.")
            self.cap = None
            return False

        # MJPEG is useful for high-resolution USB webcam modes.
        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self.target_width
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self.target_height
        )

        # Allow camera to settle.
        for _ in range(10):
            self.cap.read()

        ret, frame = self.cap.read()

        if not ret or frame is None:
            print("ERROR: Camera opened but no frame received.")
            self.close()
            return False

        height, width = frame.shape[:2]

        print(
            f"Camera ready: "
            f"{width} x {height}"
        )

        return True

    def read(self):
        """Read one frame from the camera."""

        if self.cap is None:
            return False, None

        ret, frame = self.cap.read()

        if not ret or frame is None:
            print("Camera frame read failed.")
            return False, None

        return True, frame

    def reconnect(self):
        """Attempt to reconnect the camera."""

        print("Attempting camera reconnect...")

        self.close()

        time.sleep(2)

        return self.open()

    def close(self):
        """Release the camera."""

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        print("Camera released.")