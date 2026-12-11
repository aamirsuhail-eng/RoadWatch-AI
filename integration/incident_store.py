import sqlite3
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "incidents.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_incident_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                camera_id TEXT NOT NULL,
                camera_name TEXT,
                timestamp TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                location TEXT,
                event_type TEXT,
                status TEXT DEFAULT 'Requires review',
                email_status TEXT DEFAULT 'Not attempted',
                onset_frame INTEGER,
                impact_frame INTEGER,
                confirm_frame INTEGER,
                impact_zone_json TEXT,
                suspect_vehicle_ids_json TEXT,
                suspect_evidence_json TEXT
            )
        """)


def save_incident(accident_data, email_status="Not attempted"):
    init_incident_db()

    with get_connection() as connection:
        connection.execute("""
            INSERT OR IGNORE INTO incidents (
                incident_id, camera_id, camera_name, timestamp,
                latitude, longitude, location, event_type,
                email_status, onset_frame, impact_frame, confirm_frame,
                impact_zone_json, suspect_vehicle_ids_json,
                suspect_evidence_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            accident_data["incident_id"],
            accident_data["camera_id"],
            accident_data.get("camera_name"),
            accident_data["timestamp"],
            accident_data.get("latitude"),
            accident_data.get("longitude"),
            accident_data.get("location"),
            accident_data.get("event_type"),
            email_status,
            accident_data.get("onset_frame"),
            accident_data.get("impact_frame"),
            accident_data.get("confirm_frame"),
            json.dumps(accident_data.get("impact_zone", [])),
            json.dumps(accident_data.get("suspect_vehicle_ids", [])),
            json.dumps(accident_data.get("suspect_evidence", {}))
        ))


def update_email_status(incident_id, email_status):
    init_incident_db()

    with get_connection() as connection:
        connection.execute("""
            UPDATE incidents
            SET email_status = ?
            WHERE incident_id = ?
        """, (email_status, incident_id))


def get_incidents(limit=500):
    init_incident_db()

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM incidents
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()

    incidents = []

    for row in rows:
        item = dict(row)

        item["impact_zone"] = json.loads(
            item.pop("impact_zone_json") or "[]"
        )
        item["suspect_vehicle_ids"] = json.loads(
            item.pop("suspect_vehicle_ids_json") or "[]"
        )
        item["suspect_evidence"] = json.loads(
            item.pop("suspect_evidence_json") or "{}"
        )

        incidents.append(item)

    return incidents
