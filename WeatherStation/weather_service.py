import logging
from datetime import datetime, timezone
import requests
from config import ESP32_DATA_URL, HTTP_TIMEOUT_SECONDS

def _num(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None

def read_weather():
    response = requests.get(ESP32_DATA_URL, timeout=HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    raw = response.json()

    data = {
        "temp": _num(raw.get("temp")),
        "hum": _num(raw.get("hum")),
        "press": _num(raw.get("press")),
        # ACEBOTT /data names this JSON field "alt", but its value is PM2.5.
        "alt": _num(raw.get("alt")),
        "light": _num(raw.get("light")),
        "wind": _num(raw.get("wind")),
        "vib": int(raw.get("vib", 0)),
        "uv": _num(raw.get("uv")),
        "raindrop": _num(raw.get("raindrop")),
    }

    if data["temp"] is None or data["hum"] is None:
        raise ValueError(f"Invalid ESP32 response: {raw}")

    return data

def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def log_weather(d):
    logging.info(
        "WEATHER | temp=%.2f C | hum=%.2f %% | press=%s hPa | PM2.5=%s | "
        "light=%s | wind=%s m/s | vib=%s | UV=%s | rain=%s",
        d["temp"], d["hum"], d["press"], d["alt"], d["light"], d["wind"],
        d["vib"], d["uv"], d["raindrop"]
    )
