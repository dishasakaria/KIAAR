import logging
import time

from config import (
    BASE_DIR,
    DATABASE_FILE,
    WEATHER_INTERVAL_SECONDS,
    CAPTURE_INTERVAL_SECONDS,
)

from database import Database
from logger_setup import setup_logging
from weather_service import read_weather, utc_now_iso, log_weather
from capture_service import CaptureService
from google_sync import GoogleSync


def main():
    # Start logging
    setup_logging()

    # Make sure base directory exists
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    logging.info(
        "===== SMARTCANE FIELD BASE STATION STARTING ====="
    )

    # Initialize database
    db = Database(DATABASE_FILE)

    # Initialize camera
    camera = CaptureService(db)

    # Google starts as None.
    # It will be initialized when the first Google sync is attempted.
    google = None

    # Timers
    next_weather = 0.0
    next_camera = 0.0
    next_google = 0.0

    try:
        while True:

            now = time.monotonic()

            # ==================================================
            # WEATHER
            # ==================================================
            if now >= next_weather:

                try:
                    data = read_weather()

                    db.save_weather(
                        utc_now_iso(),
                        data
                    )

                    log_weather(data)

                except Exception:
                    logging.exception(
                        "WEATHER | ESP32 read failed; "
                        "will retry next cycle"
                    )

                next_weather = (
                    now + WEATHER_INTERVAL_SECONDS
                )

            # ==================================================
            # CAMERA
            # ==================================================
            if now >= next_camera:

                try:
                    camera.capture()

                except Exception:
                    logging.exception(
                        "CAMERA | capture failed; "
                        "will retry next cycle"
                    )

                next_camera = (
                    now + CAPTURE_INTERVAL_SECONDS
                )

            # ==================================================
            # GOOGLE SHEETS + GOOGLE DRIVE
            # ==================================================
            if now >= next_google:

                try:

                    # Create GoogleSync only when needed.
                    # This allows the program to start even if
                    # Internet/Wi-Fi is not ready immediately.
                    if google is None:
                        logging.info(
                            "GOOGLE | attempting connection..."
                        )

                        google = GoogleSync()

                    # Upload pending weather readings
                    google.upload_pending_weather(db)

                    # Upload pending camera images
                    google.upload_pending_images(db)

                except Exception:
                    logging.exception(
                        "GOOGLE | sync failed; "
                        "will retry in 30 seconds"
                    )

                # Retry Google every 30 seconds
                next_google = now + 30

            # Small delay so the loop does not consume CPU
            time.sleep(1)

    except KeyboardInterrupt:

        logging.info(
            "SYSTEM | stopped by user"
        )

    except Exception:

        logging.exception(
            "SYSTEM | fatal error"
        )

    finally:

        try:
            camera.close()

        except Exception:
            logging.exception(
                "CAMERA | error while closing camera"
            )

        logging.info(
            "SYSTEM | shutdown complete"
        )


if __name__ == "__main__":
    main()