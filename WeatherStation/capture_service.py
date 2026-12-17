import logging
import cv2
from datetime import datetime

from camera_manager import CameraManager
from config import CAMERA_ID, CAPTURE_FOLDER, LIGHT_THRESHOLD
from light_checker import check_lighting

class CaptureService:
    def __init__(self, db):
        self.db = db
        self.camera = CameraManager()

    def capture(self):
        now = datetime.now()

        try:
            frame, w, h = self.camera.read_frame()

            brightness, contrast, status = check_lighting(
                frame, LIGHT_THRESHOLD
            )

            logging.info(
                "CAMERA | brightness=%.2f | contrast=%.2f | status=%s",
                brightness, contrast, status
            )

            if status == "LOW_LIGHT":
                logging.warning(
                    "CAMERA | skipped because brightness %.2f < threshold %.2f",
                    brightness, LIGHT_THRESHOLD
                )
                return False

            prefix = now.strftime(f"{CAMERA_ID}_%Y%m%d_")
            seq = self.db.next_capture_number(prefix)
            capture_id = f"{prefix}{seq:04d}"

            folder = (
                CAPTURE_FOLDER / now.strftime("%Y") /
                now.strftime("%m") / now.strftime("%d")
            )
            folder.mkdir(parents=True, exist_ok=True)

            path = folder / f"{capture_id}.jpg"

            # No crop and no resize/upscale.
            if not cv2.imwrite(
                str(path), frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            ):
                raise RuntimeError(f"Failed to save {path}")

            size = path.stat().st_size

            self.db.save_camera_capture({
                "capture_id": capture_id,
                "timestamp": now.isoformat(timespec="seconds"),
                "camera_id": CAMERA_ID,
                "width": w,
                "height": h,
                "file_path": str(path),
                "file_size": size,
                "brightness": brightness,
                "contrast": contrast,
                "light_status": status,
                "gps_lat": None,
                "gps_lon": None,
                "created_at": now.isoformat(timespec="seconds"),
            })

            logging.info(
                "CAMERA | saved=%s | resolution=%sx%s | size=%s bytes",
                path, w, h, size
            )
            return True

        except Exception:
            logging.exception("CAMERA | capture failed")
            return False

    def close(self):
        self.camera.close()
