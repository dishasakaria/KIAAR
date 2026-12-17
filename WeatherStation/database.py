import json
import sqlite3
from pathlib import Path

class Database:
    def __init__(self, db_path: Path):
        self.db_path = str(db_path)
        self.initialize()

    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self):
        with self.connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS weather_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    temperature REAL,
                    humidity REAL,
                    pressure REAL,
                    pm25 REAL,
                    light REAL,
                    wind_speed REAL,
                    vibration INTEGER,
                    uv REAL,
                    raindrop REAL,
                    raw_data TEXT,
                    uploaded INTEGER DEFAULT 0,
                    uploaded_at TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS camera_captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    capture_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    file_path TEXT NOT NULL,
                    file_size INTEGER,
                    brightness REAL,
                    contrast REAL,
                    light_status TEXT,
                    upload_status TEXT DEFAULT 'PENDING',
                    drive_file_id TEXT,
                    drive_file_path TEXT,
                    gps_lat REAL,
                    gps_lon REAL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()

    def save_weather(self, timestamp, data):
        with self.connect() as conn:
            conn.execute("""INSERT INTO weather_data
                (timestamp,temperature,humidity,pressure,pm25,light,wind_speed,
                 vibration,uv,raindrop,raw_data,uploaded)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,0)""", (
                timestamp, data.get("temp"), data.get("hum"), data.get("press"),
                data.get("alt"), data.get("light"), data.get("wind"),
                data.get("vib"), data.get("uv"), data.get("raindrop"),
                json.dumps(data, separators=(",", ":"))
            ))
            conn.commit()

    def get_pending_weather(self, limit=100):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM weather_data WHERE uploaded=0 ORDER BY id LIMIT ?",
                (limit,)).fetchall()
            return [dict(r) for r in rows]

    def mark_weather_uploaded(self, row_id, uploaded_at):
        with self.connect() as conn:
            conn.execute(
                "UPDATE weather_data SET uploaded=1,uploaded_at=? WHERE id=?",
                (uploaded_at, row_id))
            conn.commit()

    def next_capture_number(self, prefix):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT capture_id FROM camera_captures WHERE capture_id LIKE ? "
                "ORDER BY capture_id DESC LIMIT 1",
                (prefix + "%",)).fetchone()
        if not row:
            return 1
        try:
            return int(dict(row)["capture_id"].split("_")[-1]) + 1
        except Exception:
            return 1

    def save_camera_capture(self, r):
        with self.connect() as conn:
            conn.execute("""INSERT INTO camera_captures
                (capture_id,timestamp,camera_id,width,height,file_path,file_size,
                 brightness,contrast,light_status,upload_status,drive_file_id,
                 drive_file_path,gps_lat,gps_lon,created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?, 'PENDING',NULL,NULL,?,?,?)""", (
                r["capture_id"], r["timestamp"], r["camera_id"], r["width"],
                r["height"], r["file_path"], r["file_size"], r["brightness"],
                r["contrast"], r["light_status"], r.get("gps_lat"),
                r.get("gps_lon"), r["created_at"]))
            conn.commit()

    def get_pending_images(self, limit=20):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM camera_captures WHERE upload_status!='UPLOADED' "
                "ORDER BY id LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def mark_image_uploaded(self, row_id, drive_id, drive_path):
        with self.connect() as conn:
            conn.execute("""UPDATE camera_captures SET upload_status='UPLOADED',
                            drive_file_id=?,drive_file_path=? WHERE id=?""",
                         (drive_id, drive_path, row_id))
            conn.commit()

    def mark_image_failed(self, row_id):
        with self.connect() as conn:
            conn.execute(
                "UPDATE camera_captures SET upload_status='FAILED' WHERE id=?",
                (row_id,))
            conn.commit()
