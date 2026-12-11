from datetime import datetime
from uuid import uuid4

from location.location_manager import get_camera_location
from notifications.accident_workflow import run_accident_workflow
from integration.incident_store import (
    save_incident,
    update_email_status
)


class AccidentBridge:
    """
    Connects Member 1's confirmed incidents
    to Member 2's GPS, emergency workflow,
    and the shared incident database.
    """

    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.processed_count = 0
        self.session_id = uuid4().hex[:8]

    def process_new_incidents(self, monitor):
        """
        Processes only newly appended incidents.
        Saves each incident before attempting notifications.
        """

        incidents = monitor.incidents

        # Handle a monitor list reset safely.
        if len(incidents) < self.processed_count:
            self.processed_count = 0

        new_incidents = incidents[self.processed_count:]
        self.processed_count = len(incidents)

        results = []

        for incident in new_incidents:

            print("\nROADWATCH AI: NEW INCIDENT RECEIVED")

            camera = get_camera_location(self.camera_id)

            if camera is None:
                print(
                    "ERROR: Camera ID not registered:",
                    self.camera_id
                )

                results.append({
                    "success": False,
                    "reason": "Camera not registered",
                    "camera_id": self.camera_id
                })
                continue

            incident_id = (
                f"{self.camera_id}-"
                f"{self.session_id}-"
                f"{incident.confirm_frame}-"
                f"{incident.onset_frame}"
            )

            accident_data = {
                "incident_id": incident_id,
                "camera_id": self.camera_id,
                "camera_name": camera["camera_name"],
                "timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "latitude": camera["latitude"],
                "longitude": camera["longitude"],
                "location": camera["location"],
                "event_type": (
                    "Potential Road Accident - Engine Confirmed"
                ),
                "onset_frame": incident.onset_frame,
                "impact_frame": incident.impact_frame,
                "confirm_frame": incident.confirm_frame,
                "impact_zone": list(incident.zone),
                "suspect_vehicle_ids": list(
                    incident.suspects.keys()
                ),
                "suspect_evidence": incident.suspects
            }

            print("Incident ID:", incident_id)
            print("Camera:", camera["camera_name"])
            print("Location:", camera["location"])
            print(
                "Suspect vehicles:",
                accident_data["suspect_vehicle_ids"]
            )

            # Save the incident before attempting email.
            try:
                save_incident(
                    accident_data,
                    email_status="Processing"
                )
                print("Incident saved to database.")

            except Exception as error:
                print("Database save failed:", error)

                results.append({
                    "success": False,
                    "reason": "Database save failed",
                    "incident": accident_data
                })
                continue

            # Attempt the hospital and email workflow.
            try:
                success = run_accident_workflow(
                    accident_data
                )

                email_status = (
                    "Accepted by workflow"
                    if success
                    else "Workflow failed"
                )

            except Exception as error:
                print("Emergency workflow error:", error)
                success = False
                email_status = "Workflow error"

            # Update notification status independently.
            try:
                update_email_status(
                    incident_id,
                    email_status
                )
            except Exception as error:
                print("Notification status update failed:", error)

            results.append({
                "success": bool(success),
                "email_status": email_status,
                "incident": accident_data
            })

        return results
