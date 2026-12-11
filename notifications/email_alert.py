import os
import smtplib
from pathlib import Path
from email.message import EmailMessage

from dotenv import load_dotenv


# Load credentials from the project's .env file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


SENDER_EMAIL = os.getenv("SENDER_EMAIL")
APP_PASSWORD = os.getenv("APP_PASSWORD")


def send_accident_alert(
    recipient_email,
    accident_data,
    nearby_hospitals=None
):
    """
    Send an accident alert using Gmail SMTP.
    """

    if not SENDER_EMAIL or not APP_PASSWORD:
        print("Email credentials are missing.")
        return False

    try:
        message = EmailMessage()

        message["From"] = SENDER_EMAIL
        message["To"] = recipient_email
        message["Subject"] = "RoadWatch AI - Accident Alert!"

        latitude = accident_data.get("latitude", "Unknown")
        longitude = accident_data.get("longitude", "Unknown")

        google_maps_link = (
            f"https://www.google.com/maps?q={latitude},{longitude}"
        )

        email_body = f"""
ROADWATCH AI - ACCIDENT ALERT
================================

An accident event has been detected.

Camera ID: {accident_data.get('camera_id', 'Unknown')}

Event Type: {accident_data.get('event_type', 'Unknown')}

Timestamp: {accident_data.get('timestamp', 'Unknown')}

Confidence: {accident_data.get('confidence', 'Unknown')}

LOCATION DETAILS
--------------------------------

Latitude: {latitude}
Longitude: {longitude}

Google Maps Location:
{google_maps_link}


NEARBY HOSPITALS
--------------------------------
"""

        if nearby_hospitals:
            for index, hospital in enumerate(
                nearby_hospitals[:5], start=1
            ):
                name = hospital.get("name", "Unknown Hospital")
                distance = hospital.get("distance_km", "Unknown")

                email_body += (
                    f"\n{index}. {name} - {distance} km"
                )
        else:
            email_body += "\nNo nearby hospitals found."

        email_body += """

================================
This is an automated RoadWatch AI
prototype notification.

SMTP acceptance does not confirm
that emergency services received
or acted on this message.
"""

        message.set_content(email_body)

        # Connect securely to Gmail
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as server:

            server.starttls()

            server.login(
                SENDER_EMAIL,
                APP_PASSWORD.replace(" ", "")
            )

            server.send_message(message)

        print("Email alert accepted by Gmail SMTP!")
        return True

    except Exception as error:
        print("Email alert failed:", error)
        return False


# Test the email alert system
if __name__ == "__main__":

    test_accident = {
        "camera_id": "CAM001",
        "timestamp": "2026-11-02 20:00:00",
        "latitude": 14.4644,
        "longitude": 75.9218,
        "event_type": "Vehicle Collision",
        "confidence": 0.96
    }

    test_hospitals = [
        {
            "name": "Sample City Hospital",
            "distance_km": 0.53
        },
        {
            "name": "Sample Central Hospital",
            "distance_km": 0.56
        }
    ]

    # Send the test email to your own Gmail account
    recipient = SENDER_EMAIL

    if recipient:
        send_accident_alert(
            recipient,
            test_accident,
            test_hospitals
        )
    else:
        print("Please configure your Gmail credentials.")
