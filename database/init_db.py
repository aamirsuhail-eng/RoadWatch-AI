import sqlite3
from pathlib import Path

# Database location
DB_PATH = Path(__file__).parent / "camera_locations.db"

# Connect to database
connection = sqlite3.connect(DB_PATH)

cursor = connection.cursor()

# Create camera table
cursor.execute("""
CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    camera_name TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    location TEXT NOT NULL
)
""")

# Insert a demo camera
cursor.execute("""
INSERT OR IGNORE INTO cameras
(camera_id, camera_name, latitude, longitude, location)
VALUES (?, ?, ?, ?, ?)
""", (
    "CAM001",
    "Main Road Camera",
    14.4644,
    75.9218,
    "Davangere, Karnataka"
))

# Save changes
connection.commit()

# Display camera information
cursor.execute("SELECT * FROM cameras")

cameras = cursor.fetchall()

print("\nROADWATCH AI - CAMERA DATABASE")
print("--------------------------------")

for camera in cameras:
    print("Camera ID:", camera[0])
    print("Camera Name:", camera[1])
    print("Latitude:", camera[2])
    print("Longitude:", camera[3])
    print("Location:", camera[4])
    print("--------------------------------")

connection.close()

print("\nDatabase created successfully!")
