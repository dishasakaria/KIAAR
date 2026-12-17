import os
import time
from datetime import datetime

import cv2

from camera_manager import CameraManager
from light_checker import LightChecker


class CaptureService:
    """
    SmartCane camera capture service.

    Flow:
        Camera -> Light Check -> Save image

    During testing the interval can be short.
    Production will use 10 minutes.
    """

    def __init__(
        self,
        capture_interval_seconds=30,
        capture_root="captures"
    ):
        self.capture_interval_seconds = capture_interval_seconds
        self.capture_root = capture_root

        self.camera = CameraManager()
        self.light_checker = LightChecker()

        self.capture_number = 0

    def create_capture_folder(self):
        """
        Create a date-based folder:

        captures/
            YYYY/
                MM/
                    DD/
        """

        now = datetime.now()

        folder = os.path.join(
            self.capture_root,
            now.strftime("%Y"),
            now.strftime("%m"),
            now.strftime("%d")
        )

        os.makedirs(folder, exist_ok=True)

        return folder

    def generate_filename(self):
        """
        Generate a unique filename.
        """

        now = datetime.now()

        self.capture_number += 1

        timestamp = now.strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        return (
            f"CAM_R1_{timestamp}_"
            f"{self.capture_number:04d}.jpg"
        )

    def save_image(self, frame):
        """
        Save the original camera frame as JPEG.
        """

        folder = self.create_capture_folder()

        filename = self.generate_filename()

        filepath = os.path.join(
            folder,
            filename
        )

        success = cv2.imwrite(
            filepath,
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                100
            ]
        )

        if not success:
            print("ERROR: Failed to save image.")
            return None

        return filepath

    def capture_once(self):
        """
        Perform one complete capture cycle.
        """

        print("\n" + "-" * 60)

        capture_time = datetime.now()

        print(
            "Capture cycle:",
            capture_time.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )

        # ----------------------------------
        # Get camera frame
        # ----------------------------------

        success, frame = self.camera.read()

        if not success:

            print("Camera read failed.")

            print("Attempting reconnect...")

            if self.camera.reconnect():

                print(
                    "Camera reconnected. "
                    "Retrying capture."
                )

                success, frame = self.camera.read()

            if not success:

                print(
                    "Camera unavailable. "
                    "Capture skipped."
                )

                return None

        # ----------------------------------
        # Check lighting
        # ----------------------------------

        light = self.light_checker.analyze(frame)

        print(
            f"Brightness: "
            f"{light['brightness']:.1f}"
        )

        print(
            f"Contrast: "
            f"{light['contrast']:.1f}"
        )

        print(
            f"Dark pixels: "
            f"{light['dark_pixel_percentage']:.1f}%"
        )

        # ----------------------------------
        # Low light
        # ----------------------------------

        if not light["sufficient_light"]:

            print(
                "LOW LIGHT → "
                "capture skipped."
            )

            return {
                "status": "SKIPPED_LOW_LIGHT",
                "timestamp": capture_time,
                "light": light
            }

        # ----------------------------------
        # Good light → save
        # ----------------------------------

        filepath = self.save_image(frame)

        if filepath is None:
            return {
                "status": "SAVE_FAILED",
                "timestamp": capture_time,
                "light": light
            }

        height, width = frame.shape[:2]

        file_size = os.path.getsize(filepath)

        print(
            "IMAGE CAPTURED"
        )

        print(
            f"Resolution: "
            f"{width} x {height}"
        )

        print(
            f"File: {filepath}"
        )

        print(
            f"Size: "
            f"{file_size / (1024 * 1024):.2f} MB"
        )

        return {
            "status": "CAPTURED",
            "timestamp": capture_time,
            "filepath": filepath,
            "width": width,
            "height": height,
            "file_size": file_size,
            "light": light
        }

    def run(self):
        """
        Start the continuous capture loop.
        """

        print("=" * 60)
        print("SmartCane Capture Service")
        print("=" * 60)

        print(
            f"Capture interval: "
            f"{self.capture_interval_seconds} seconds"
        )

        print(
            "Press Ctrl+C to stop."
        )

        # ----------------------------------
        # Start camera
        # ----------------------------------

        if not self.camera.open():

            print(
                "ERROR: Could not start camera."
            )

            return

        try:

            while True:

                start_time = time.time()

                self.capture_once()

                elapsed = (
                    time.time() - start_time
                )

                wait_time = max(
                    0,
                    self.capture_interval_seconds
                    - elapsed
                )

                print(
                    f"\nNext capture in "
                    f"{wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

        except KeyboardInterrupt:

            print(
                "\nCapture service stopped."
            )

        finally:

            self.camera.close()