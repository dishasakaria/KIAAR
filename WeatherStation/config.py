from pathlib import Path

BASE_DIR = Path(r"C:\WeatherStation")

# ---------- ESP32 ----------
ESP32_IP = "192.168.137.129"
ESP32_DATA_URL = f"http://{ESP32_IP}/data"
WEATHER_INTERVAL_SECONDS = 60

# ---------- Camera ----------
CAMERA_NAME = "Logitech BRIO"
CAMERA_ID = "CAM_R1"
TARGET_WIDTH = 3840
TARGET_HEIGHT = 2160

TEST_MODE = False
CAPTURE_INTERVAL_SECONDS = 30 if TEST_MODE else 600
LIGHT_THRESHOLD = 35.0

# ---------- Local storage ----------
CAPTURE_FOLDER = BASE_DIR / "captures"
LOG_FOLDER = BASE_DIR / "logs"
DATABASE_FILE = BASE_DIR / "smartcane.db"

# ---------- Google ----------
# IMPORTANT:
# The service-account method cannot upload files into a normal "My Drive"
# folder because service accounts do not have their own Drive storage quota.
#
# We therefore use OAuth for your own Google account.
GOOGLE_WEB_APP_URL = "https://script.google.com/macros/s/AKfycbwGRevT3N79SLXW1VrTRBCPCEAe_k1g9caoxLL3fn7Kej2nQXFjuWPBlhSZRJj9ec24/exec"

GOOGLE_WEB_APP_SECRET = "Smartcane_KIIAR"

GOOGLE_SHEET_ID = "14fQ0t7oCd0LsIFi7bbyjDzPiMRI1ih0hLAYTqUacckc"
GOOGLE_DRIVE_FOLDER_NAME = "smartcane_images"

HTTP_TIMEOUT_SECONDS = 10
LOG_FILE = LOG_FOLDER / "weather_station.log"

# Sheet headers / units
WEATHER_HEADERS = [
    "Timestamp (UTC)",
    "Temperature (°C)",
    "Humidity (%)",
    "Atmospheric Pressure (hPa)",
    "PM2.5",
    "Light",
    "Wind Speed (m/s)",
    "Vibration",
    "UV",
    "Raindrop",
]
