import base64
import logging
from pathlib import Path

import requests

from config import (
    GOOGLE_WEB_APP_URL,
    GOOGLE_WEB_APP_SECRET,
)


class GoogleSync:

    def __init__(self):
        self.enabled = False

        if not GOOGLE_WEB_APP_URL:
            logging.warning("GOOGLE | Web App URL not configured")
            return

        if not GOOGLE_WEB_APP_SECRET:
            logging.warning("GOOGLE | Web App secret not configured")
            return

        self.enabled = True

        logging.info("GOOGLE | headless web app sync ready")

    def upload_pending_weather(self, db):
        if not self.enabled:
            return

        for row in db.get_pending_weather(100):

            payload = {
                "secret": GOOGLE_WEB_APP_SECRET,
                "type": "weather",

                "timestamp": row["timestamp"],
                "temperature": row["temperature"],
                "humidity": row["humidity"],
                "pressure": row["pressure"],
                "pm25": row["pm25"],
                "light": row["light"],
                "wind_speed": row["wind_speed"],
                "vibration": row["vibration"],
                "uv": row["uv"],
                "raindrop": row["raindrop"],
            }

            try:

                response = requests.post(
                    GOOGLE_WEB_APP_URL,
                    json=payload,
                    timeout=30,
                )

                response.raise_for_status()

                result = response.json()

                if not result.get("success"):
                    raise RuntimeError(result.get("error"))

                db.mark_weather_uploaded(
                    row["id"],
                    self.now()
                )

                logging.info(
                    "GOOGLE | weather uploaded | local_id=%s",
                    row["id"]
                )

            except Exception:
                logging.exception(
                    "GOOGLE | weather upload failed; queued for retry | local_id=%s",
                    row["id"]
                )
                break

    def upload_pending_images(self, db):
        if not self.enabled:
            return

        for row in db.get_pending_images(20):

            path = Path(row["file_path"])

            if not path.exists():
                logging.error(
                    "GOOGLE | image missing: %s",
                    path
                )

                db.mark_image_failed(row["id"])
                continue

            try:

                image_bytes = path.read_bytes()

                image_base64 = base64.b64encode(
                    image_bytes
                ).decode("utf-8")

                payload = {
                    "secret": GOOGLE_WEB_APP_SECRET,
                    "type": "image",

                    "filename": path.name,

                    "image_base64": image_base64,
                }

                response = requests.post(
                    GOOGLE_WEB_APP_URL,
                    json=payload,
                    timeout=120,
                )

                response.raise_for_status()

                result = response.json()

                if not result.get("success"):
                    raise RuntimeError(result.get("error"))

                db.mark_image_uploaded(
                    row["id"],
                    result.get("file_id"),
                    path.name,
                )

                logging.info(
                    "GOOGLE | image uploaded | %s",
                    path
                )

            except Exception:
                logging.exception(
                    "GOOGLE | image upload failed; queued for retry | %s",
                    path
                )
                break

    @staticmethod
    def now():
        from datetime import datetime, timezone

        return datetime.now(
            timezone.utc
        ).isoformat(
            timespec="seconds"
        )