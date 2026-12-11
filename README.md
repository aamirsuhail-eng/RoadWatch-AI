# RoadWatch AI
### AI-Based Road Accident Detection and Emergency Alert System

## Overview
RoadWatch AI is an AI-powered road safety system designed to detect potential road accidents through live camera feeds and automate emergency response workflows.

## Key Features
- Real-time vehicle detection using YOLO.
- Accident detection using visual evidence analysis.
- Live camera monitoring through a Streamlit dashboard.
- Automatic incident recording using SQLite.
- Nearby hospital identification using location services.
- Email-based emergency notifications.
- Accident event timeline and monitoring dashboard.

## Technologies Used
- Python
- YOLO
- OpenCV
- Streamlit
- Streamlit WebRTC
- SQLite
- Geopy
- OpenStreetMap
- SMTP

## Project Structure
- `roadwatch_engine.py` – Core accident detection engine.
- `integration/` – Detection and dashboard integration.
- `detection/` – Vehicle detection modules and model.
- `location/` – Camera location and hospital lookup.
- `notifications/` – Emergency notification workflow.
- `database/` – Database initialization.
- `member3_dashboard/` – Streamlit dashboard.
- `yolo11n.pt` – YOLO detection model.

## Local Setup

1. Clone this repository.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Configure email credentials using environment variables:
   - `SENDER_EMAIL`
   - `APP_PASSWORD`

4. Start the dashboard:

   `streamlit run member3_dashboard/RoadWatchAI_Dashboard/app.py`

## Deployment
The dashboard can be deployed using Streamlit Community Cloud by connecting this GitHub repository and selecting the dashboard entry-point file.

## Note
This project is an academic demonstration system. Accident alerts should be reviewed by authorized personnel and should not replace official emergency services.