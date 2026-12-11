# RoadWatch AI Dashboard

A Streamlit-based RoadWatch AI dashboard with a futuristic dark interface and a browser-based live webcam preview.

## Included

- Command Centre
- Live Accident Detection dashboard interface
- Accident Event Timeline
- Emergency Call Assistant
- First Responder Guidance
- Blackspot Analyzer
- Evidence Integrity
- Accident Evidence Report
- Impact Zone Visualizer
- Live Camera Monitoring with webcam preview

## Important integration note

The Live Camera Monitoring page currently provides **camera preview only**. It does not run YOLO, vehicle tracking, or accident detection. Member 3 can connect the detection/backend components separately.

## Setup (macOS / Linux)

1. Extract the ZIP file.
2. Open Terminal and move into the extracted folder:

   ```bash
   cd RoadWatchAI_Dashboard
   ```

3. Create and activate a virtual environment (optional but recommended):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the dashboard:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in Terminal. Go to **Live Camera Monitoring**, click **Start**, and allow camera permission in the browser.

## Notes

- Webcam access requires browser camera permission.
- Localhost is suitable for local testing. A deployed app needs HTTPS for browser camera access.
- Generated reports and downloads are created when the corresponding dashboard features are used.
