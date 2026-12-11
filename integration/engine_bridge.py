from datetime import datetime
from uuid import uuid4

from location.location_manager import get_camera_location
from integration.incident_store import save_incident, update_email_status
from notifications.accident_workflow import run_accident_workflow


class EngineAccidentBridge:
    def __init__(self, camera_id="CAM001"):
        self.camera_id = camera_id
        self.session_id = uuid4().hex[:8]
        self.processed_event_ids = set()

    def process_events(self, engine):
        results = []

        for event in engine.events:
            if event.status != "CONFIRMED":
                continue

            if event.eid in self.processed_event_ids:
                continue

            camera = get_camera_location(self.camera_id)

            if camera is None:
                print(f"Camera {self.camera_id} not found. Event will be retried.")
                continue

            data = event.to_dict()
            incident_id = (
                f"{self.camera_id}-{self.session_id}-{event.eid}"
            )

            accident_data = {
                "incident_id": incident_id,
                "camera_id": self.camera_id,
                "camera_name": camera["camera_name"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "latitude": camera["latitude"],
                "longitude": camera["longitude"],
                "location": camera["location"],
                "event_type": "Road Accident - Engine Confirmed",
                "confidence": data["score"],
                "impact_zone": data["zone_px"],
                "suspect_vehicle_ids": list(data["participants"].keys()),
                "suspect_evidence": data,
                # Engine times are seconds, not frame numbers.
                "onset_frame": None,
                "impact_frame": None,
                "confirm_frame": None,
            }

            print("\nConfirmed event received:", incident_id)

            try:
                save_incident(accident_data, email_status="Processing")
            except Exception as error:
                print("Could not save incident:", error)
                continue

            # Mark processed after successful database insertion attempt.
            self.processed_event_ids.add(event.eid)

            try:
                success = run_accident_workflow(accident_data)
                status = "Accepted by workflow" if success else "Workflow failed"
            except Exception as error:
                print("Accident workflow error:", error)
                status = "Workflow failed"

            try:
                update_email_status(incident_id, status)
            except Exception as error:
                print("Could not update email status:", error)

            results.append({
                "incident_id": incident_id,
                "email_status": status,
            })

        return results
