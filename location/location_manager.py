import sqlite3
from pathlib import Path

# Database path
DB_PATH = (
    Path(__file__).parent.parent
    / "database"
    / "camera_locations.db"
)

def ensure_camera_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS cameras (
                camera_id TEXT PRIMARY KEY,
                camera_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                location TEXT NOT NULL
            )
        """)

        connection.execute("""
            INSERT OR IGNORE INTO cameras
            (camera_id, camera_name, latitude, longitude, location)
            VALUES (?, ?, ?, ?, ?)
        """, ("CAM001", "Main Road Camera", 14.4644, 75.9218,
              "Davangere, Karnataka"))


def get_camera_location(camera_id):
    ensure_camera_db()

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "SELECT * FROM cameras WHERE camera_id = ?",
        (camera_id,)
    )

    camera = cursor.fetchone()
    connection.close()

    if camera:
        return {
            "camera_id": camera[0],
            "camera_name": camera[1],
            "latitude": camera[2],
            "longitude": camera[3],
            "location": camera[4]
        }

    return None


# Test the function
if __name__ == "__main__":

    camera_id = input("Enter Camera ID: ")

    result = get_camera_location(camera_id)

    if result:
        print("\nCAMERA FOUND!")
        print("-------------------------")
        print("Camera ID:", result["camera_id"])
        print("Camera Name:", result["camera_name"])
        print("Latitude:", result["latitude"])
        print("Longitude:", result["longitude"])
        print("Location:", result["location"])
    else:
        print("\nCamera ID not found!")