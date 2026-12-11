import os
import sys
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")


# Import existing project modules
from location.hospital_finder import find_nearby_hospitals
from notifications.email_alert import send_accident_alert


# ==========================================
# ACCIDENT WORKFLOW
# ==========================================

def run_accident_workflow(accident_data):

    print("\n========================================")
    print("          ROADWATCH AI")
    print("       ACCIDENT ALERT SYSTEM")
    print("========================================")

    # Step 1: Validate accident information

    latitude = accident_data.get("latitude")
    longitude = accident_data.get("longitude")

    if latitude is None or longitude is None:
        print("\nERROR: Accident coordinates are missing.")
        return False

    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (ValueError, TypeError):
        print("\nERROR: Invalid accident coordinates.")
        return False

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        print("\nERROR: Coordinates are outside valid ranges.")
        return False

    accident_data["latitude"] = latitude
    accident_data["longitude"] = longitude

    if not accident_data.get("timestamp"):
        accident_data["timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    print("\n[1] ACCIDENT INFORMATION")
    print("----------------------------------------")
    print("Camera ID:", accident_data.get("camera_id"))
    print("Event:", accident_data.get("event_type"))
    print("Confidence:", accident_data.get("confidence"))
    print("Latitude:", latitude)
    print("Longitude:", longitude)

    # Step 2: Find nearby hospitals

    print("\n[2] SEARCHING FOR NEARBY HOSPITALS...")
    print("----------------------------------------")

    try:
        nearby_hospitals = find_nearby_hospitals(
            latitude,
            longitude
        )

        if nearby_hospitals:
            print("\nNearby hospitals found:")

            for index, hospital in enumerate(
                nearby_hospitals[:5], start=1
            ):
                name = hospital.get("name", "Unknown Hospital")
                distance = hospital.get("distance_km", "Unknown")

                print(f"{index}. {name} - {distance} km")

        else:
            print("No nearby hospitals found.")

            nearby_hospitals = []

    except Exception as error:
        print("Hospital search failed:", error)
        nearby_hospitals = []

    # Step 3: Get email recipient

    print("\n[3] PREPARING EMAIL NOTIFICATION...")
    print("----------------------------------------")

    recipient_email = os.getenv("SENDER_EMAIL")

    if not recipient_email:
        print("ERROR: Gmail recipient is not configured.")
        return False

    # Step 4: Send accident alert

    print("\n[4] SENDING EMAIL ALERT...")
    print("----------------------------------------")

    email_status = send_accident_alert(
        recipient_email,
        accident_data,
        nearby_hospitals
    )

    if email_status:
        print("\nSUCCESS!")
        print("Accident alert accepted by Gmail SMTP.")
        print("Recipient:", recipient_email)
    else:
        print("\nFAILED!")
        print("Could not submit the email alert.")

    print("\n========================================")
    print("          WORKFLOW COMPLETED")
    print("========================================")

    return email_status


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    # Simulated accident information

    test_accident = {
        "camera_id": "CAM001",
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "latitude": 14.4644,
        "longitude": 75.9218,
        "event_type": "Vehicle Collision",
        "confidence": 0.96
    }

    run_accident_workflow(test_accident)