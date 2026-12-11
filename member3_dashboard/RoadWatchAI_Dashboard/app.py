import os
import sys
from pathlib import Path
import streamlit as st
from streamlit_webrtc import webrtc_streamer
import pandas as pd
import hashlib
import io
import html
import random
from datetime import datetime, date
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

# =========================================================
# ROADWATCH AI PROJECT INTEGRATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
for key in ("SENDER_EMAIL", "APP_PASSWORD"):
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])
        
from integration.incident_store import get_incidents
from integration.dashboard_camera import RoadWatchDashboardProcessor


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RoadWatch AI | Smart City Command Centre",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. SESSION STATE
# =========================================================

defaults = {
    "timeline": [],
    "blackspots": [
        {"location": "NH-48 Junction", "incidents": 12},
        {"location": "City Bus Stand", "incidents": 8},
        {"location": "Ring Road", "incidents": 6},
        {"location": "Railway Circle", "incidents": 4},
        {"location": "Market Road", "incidents": 3}
    ],
    "evidence_registry": {},
    "audit_log": [],
    "camera_status": {
        "CAM-01": True,
        "CAM-02": True,
        "CAM-03": False,
        "CAM-04": True,
        "CAM-05": True,
        "CAM-06": False
    },
    "generated_report": None,
    "emergency_message": "",
    "demo_detection": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value



# =========================================================
# 3. FUTURISTIC DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --bg: #050b14;
    --panel: #0c1b2a;
    --panel2: #10253a;
    --cyan: #22d9ff;
    --blue: #168bff;
    --green: #35e69a;
    --red: #ff536b;
    --muted: #8da9bd;
    --border: #1b405a;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 75% 0%, #102b43 0%, transparent 35%),
        radial-gradient(ellipse at 0% 55%, #0b1c30 0%, transparent 40%),
        #050b14;
    color: #e8f5ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071321, #091827);
    border-right: 1px solid #1a405b;
}

[data-testid="stSidebar"] * {
    color: #d9ebf8;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 7px 4px;
}

h1, h2, h3, h4 {
    color: #eaf7ff;
    font-weight: 800;
}

p, label {
    color: #b9cddd;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #10263b, #0a1827);
    border: 1px solid #204762;
    border-radius: 13px;
    padding: 17px;
    box-shadow: 0 0 18px rgba(0, 174, 255, 0.04);
    min-height: 115px;
}

[data-testid="stMetricLabel"] {
    color: #93b5ca !important;
}

[data-testid="stMetricValue"] {
    color: #27d9ff !important;
    font-weight: 800;
}

[data-testid="stMetricDelta"] {
    font-size: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(100deg, #087eac, #00bde0);
    color: white;
    border: 1px solid #1bc7ed;
    border-radius: 8px;
    font-weight: 700;
    transition: all .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #22d9ff;
    color: #06121e;
    border-color: #22d9ff;
    box-shadow: 0 0 16px rgba(34,217,255,.3);
    transform: translateY(-1px);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #20445e;
    border-radius: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #20445e;
    border-radius: 10px;
}

hr {
    border-color: #1d3d54;
}

.rw-topbar {
    padding: 18px 22px;
    background: linear-gradient(105deg, #0d2135, #102c43);
    border: 1px solid #22516e;
    border-radius: 14px;
    margin-bottom: 18px;
    box-shadow: 0 0 25px rgba(0,190,255,.06);
    animation: appear .7s ease;
}

.rw-brand {
    font-size: 28px;
    font-weight: 900;
    color: #22d9ff;
    letter-spacing: 2px;
    text-shadow: 0 0 15px rgba(34,217,255,.35);
}

.rw-page-title {
    font-size: 20px;
    font-weight: 800;
    color: white;
    margin-top: 6px;
}

.rw-subtitle {
    color: #9bb8cc;
    font-size: 12px;
    margin-top: 4px;
}

.rw-live {
    color: #43f3a4;
    border: 1px solid #258b68;
    background: #0c3028;
    padding: 6px 12px;
    border-radius: 25px;
    display: inline-block;
    font-size: 11px;
    font-weight: 800;
    animation: pulse 2s infinite;
}

.rw-card {
    background: linear-gradient(145deg, #10263a, #0a1827);
    border: 1px solid #20435c;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 10px;
    transition: all .25s ease;
}

.rw-card:hover {
    border-color: #22bce7;
    box-shadow: 0 0 18px rgba(34,217,255,.09);
    transform: translateY(-2px);
}

.rw-label {
    color: #8daec4;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.rw-value {
    color: #23d9ff;
    font-size: 26px;
    font-weight: 900;
    margin-top: 8px;
}

.rw-section {
    font-size: 17px;
    font-weight: 800;
    color: #25d9ff;
    margin: 15px 0 10px 0;
}

.rw-online {
    color: #49f0a2;
    font-size: 12px;
    font-weight: 800;
}

.rw-offline {
    color: #ff6879;
    font-size: 12px;
    font-weight: 800;
}

.rw-alert {
    border: 1px solid #a83d50;
    background: linear-gradient(110deg, #321922, #21131e);
    border-radius: 12px;
    padding: 17px;
}

.rw-info {
    border: 1px solid #22627e;
    background: linear-gradient(110deg, #102a3c, #0c2032);
    border-radius: 12px;
    padding: 17px;
}

.rw-green {
    border: 1px solid #267b5c;
    background: linear-gradient(110deg, #102d27, #0c211e);
    border-radius: 12px;
    padding: 15px;
}

.rw-city {
    background: linear-gradient(145deg, #091827, #0c2032);
    border: 1px solid #24516d;
    border-radius: 15px;
    padding: 18px;
    position: relative;
    overflow: hidden;
}

.rw-city:before {
    content: "";
    position: absolute;
    inset: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 34px,
        rgba(34,217,255,.045) 35px
    );
    pointer-events: none;
}

.rw-city-title {
    color: #22d9ff;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1px;
}

.rw-road {
    background: #21394c;
    border: 1px solid #31536a;
    border-radius: 8px;
    padding: 10px;
    text-align: center;
    color: #c8eaff;
    font-size: 12px;
    margin: 8px 0;
}

.rw-node {
    display: inline-block;
    padding: 9px 11px;
    border-radius: 9px;
    margin: 5px;
    background: #132e43;
    border: 1px solid #2b6381;
    color: #dff7ff;
    font-size: 12px;
}

.rw-camera {
    background: linear-gradient(145deg, #10283b, #0a1826);
    border: 1px solid #214862;
    border-radius: 11px;
    padding: 13px;
    min-height: 100px;
}

.rw-camera-icon {
    font-size: 25px;
}

.rw-camera-name {
    font-size: 13px;
    font-weight: 800;
    color: white;
}

.rw-glow {
    animation: glow 2.4s ease-in-out infinite alternate;
}

@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 rgba(53,230,154,0); }
    50% { box-shadow: 0 0 12px rgba(53,230,154,.25); }
}

@keyframes glow {
    from { text-shadow: 0 0 4px #22d9ff; }
    to { text-shadow: 0 0 17px #22d9ff; }
}

@keyframes appear {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. COMMON FUNCTIONS
# =========================================================

def esc(value):
    return html.escape(str(value))


def header(title, subtitle):
    now = datetime.now()
    st.markdown(f"""
    <div class="rw-topbar">
        <div style="display:flex;justify-content:space-between;
                    align-items:center;gap:12px;flex-wrap:wrap;">
            <div>
                <div class="rw-brand rw-glow">ROADWATCH AI</div>
                <div class="rw-page-title">{esc(title)}</div>
                <div class="rw-subtitle">{esc(subtitle)}</div>
            </div>
            <div style="text-align:right;">
                <div class="rw-live">● DEMO MONITORING ONLINE</div>
                <div style="font-size:12px;color:#9bb8cc;margin-top:9px;">
                    {now.strftime('%d %b %Y')} |
                    {now.strftime('%I:%M:%S %p')}
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def section(title):
    st.markdown(
        f'<div class="rw-section">{esc(title)}</div>',
        unsafe_allow_html=True
    )


def demo_notice():
    st.info(
        "DEMO MODE — Sample data and simulated results are being used. "
        "Live CCTV, YOLO detection, emergency dispatch and external "
        "integrations are not connected yet."
    )


def metric_card(label, value, color="#22d9ff"):
    st.markdown(f"""
    <div class="rw-card">
        <div class="rw-label">{esc(label)}</div>
        <div class="rw-value" style="color:{color};">{esc(value)}</div>
    </div>
    """, unsafe_allow_html=True)


def make_pdf(title, details):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="RWTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#087da9"),
        fontSize=19,
        spaceAfter=18
    ))

    story = [
        Paragraph(esc(title), styles["RWTitle"]),
        Paragraph("ROADWATCH AI - DEMONSTRATION REPORT", styles["Heading2"]),
        Spacer(1, 18)
    ]

    rows = [["Field", "Details"]]
    for key, value in details.items():
        rows.append([
            Paragraph(esc(key), styles["BodyText"]),
            Paragraph(esc(value), styles["BodyText"])
        ])

    table = Table(rows, colWidths=[135, 345])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087da9")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#9ab4c4")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f1f7fa")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.extend([
        table,
        Spacer(1, 20),
        Paragraph(
            "This is a demonstration report, not an official "
            "accident investigation document.",
            styles["Italic"]
        )
    ])

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:15px 0 20px;">
        <div style="font-size:44px;">🛡️</div>
        <div style="font-size:22px;font-weight:900;color:#22d9ff;">
            ROADWATCH AI
        </div>
        <div style="font-size:10px;color:#8daec4;letter-spacing:1.5px;">
            SMART CITY SURVEILLANCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    pages = [
        "Command Centre",
        "Live Accident Detection",
        "Accident Event Timeline",
        "Emergency Call Assistant",
        "First Responder Guidance",
        "Blackspot Analyzer",
        "Evidence Integrity",
        "Accident Evidence Report",
        "Impact Zone Visualizer",
        "Live Camera Monitoring"
    ]

    selected_page = st.radio(
        "MAIN NAVIGATION",
        pages,
        format_func=lambda x: {
            "Command Centre": "🏠  Command Centre",
            "Live Accident Detection": "🎥  CCTV Analysis",
            "Accident Event Timeline": "⏱️  Incident Timeline",
            "Emergency Call Assistant": "📞  Emergency Assistant",
            "First Responder Guidance": "🚑  Responder Guidance",
            "Blackspot Analyzer": "📍  Blackspot Analyzer",
            "Evidence Integrity": "🔐  Evidence Integrity",
            "Accident Evidence Report": "📄  Evidence Reports",
            "Impact Zone Visualizer": "🗺️  Impact Zone",
            "Live Camera Monitoring": "📹  Live Camera Monitoring"
        }[x]
    )

    st.markdown("---")

    online_count = sum(st.session_state.camera_status.values())
    total_cameras = len(st.session_state.camera_status)

    st.markdown(f"""
    <div class="rw-green">
        <b>● SYSTEM STATUS</b><br>
        <span style="color:#49f0a2;">DASHBOARD ONLINE</span><br>
        <small>{online_count}/{total_cameras} demo cameras online</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")
    st.caption("RoadWatch AI | Project Demo")
    st.caption("Frontend demonstration build")


# =========================================================
# 6. COMMAND CENTRE
# =========================================================

if selected_page == "Command Centre":

    header(
        "SMART CITY COMMAND CENTRE",
        "Intelligent traffic and accident monitoring system"
    )

    demo_notice()

    # Load persistent incidents from the shared database
    try:
        timeline = get_incidents()
    except Exception as error:
        st.error(f"Unable to load incident database: {error}")
        timeline = []

    total_incidents = len(timeline)
    pending = sum(
        x["status"] != "Reviewed" for x in timeline
    )
    online = sum(st.session_state.camera_status.values())

    c1, c2, c3, c4 = st.columns(4)


    with c1:
        st.metric("Total Incidents", total_incidents, "Demo records")
    with c2:
        st.metric("Alerts Generated", 2, "Illustrative")
    with c3:
        st.metric("Awaiting Review", pending, "Demo records")
    with c4:
        st.metric("Active Cameras", f"{online}/6", "Demo status")

    st.markdown("---")

    left, right = st.columns([1.8, 1])

    with left:
        section("🌆 Smart City Surveillance Map")

        st.markdown("""
        <div class="rw-city">
            <div class="rw-city-title">CITY MONITORING GRID</div>
            <div style="text-align:center;margin-top:15px;">
                <span class="rw-node">🏢 CITY CENTRE</span>
                <span class="rw-node">🏥 HOSPITAL</span>
            </div>
            <div class="rw-road">━━━━━━ NH-48 MAIN ROAD ━━━━━━</div>
            <div style="text-align:center;">
                <span class="rw-node">📹 CAM-01</span>
                <span class="rw-node">🔴 ACCIDENT</span>
                <span class="rw-node">📹 CAM-02</span>
            </div>
            <div class="rw-road">━━━━━━ RING ROAD ━━━━━━</div>
            <div style="text-align:center;">
                <span class="rw-node">📹 CAM-03</span>
                <span class="rw-node">🏥 MEDICAL CENTRE</span>
                <span class="rw-node">📹 CAM-04</span>
            </div>
            <div class="rw-road">━━━━━━ MARKET ROAD ━━━━━━</div>
            <div style="text-align:center;margin-top:12px;">
                <span style="color:#ff6678;">🔴 Incident</span>
                &nbsp;&nbsp;
                <span style="color:#26c8ff;">🔵 Camera</span>
                &nbsp;&nbsp;
                <span style="color:#48e99b;">🟢 Hospital</span>
            </div>
            <div style="text-align:center;font-size:10px;color:#8daec4;
                        margin-top:13px;">
                Illustrative city layout - not a live geographical map
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        section("🚨 Latest Incident")

        if timeline:
            latest = timeline[0]

            st.markdown(f"""
            <div class="rw-alert">
                <div style="color:#ff7283;font-size:12px;font-weight:800;">
                    ● INCIDENT ALERT
                </div>
                <h3>{esc(latest['event_type'] or 'Road Accident')}</h3>
                <p><b>ID:</b> {esc(latest['incident_id'])}</p>
                <p><b>Camera:</b> {esc(latest['camera_name'] or latest['camera_id'])}</p>
                <p><b>Location:</b> {esc(latest['location'] or 'Unknown')}</p>
                <p><b>Time:</b> {esc(latest['timestamp'])}</p>
                <p><b>Suspect Vehicles:</b> {esc(str(latest['suspect_vehicle_ids']))}</p>
                <p><b>Email Status:</b> {esc(latest['email_status'])}</p>
                <p><b>Review Status:</b> {esc(latest['status'])}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No detected incidents have been recorded yet.")

        st.markdown("")


    st.markdown("")
    st.markdown("""
        <div class="rw-info">
            <b>🏥 NEAREST HOSPITAL</b>
            <h3>City General Hospital</h3>
            <p>Illustrative distance: 2.4 km</p>
            <span style="color:#49f0a2;">Demo notification status</span>
        </div>
        """, unsafe_allow_html=True)

    # Camera monitoring cards
    section("📹 CCTV Camera Network")

    camera_cols = st.columns(3)

    camera_locations = {
        "CAM-01": "NH-48 Junction",
        "CAM-02": "City Bus Stand",
        "CAM-03": "Railway Circle",
        "CAM-04": "Ring Road",
        "CAM-05": "Market Road",
        "CAM-06": "College Road"
    }

    for i, (camera, location) in enumerate(camera_locations.items()):
        is_online = st.session_state.camera_status[camera]

        with camera_cols[i % 3]:
            status_text = "● ONLINE" if is_online else "● OFFLINE"
            status_class = "rw-online" if is_online else "rw-offline"

            st.markdown(f"""
            <div class="rw-camera">
                <div class="rw-camera-icon">📹</div>
                <div class="rw-camera-name">{camera}</div>
                <div style="font-size:11px;color:#8daec4;">
                    {esc(location)}
                </div>
                <div class="{status_class}" style="margin-top:8px;">
                    {status_text}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with st.expander("Manage demonstration camera status"):
        selected_camera = st.selectbox(
            "Choose camera",
            list(camera_locations.keys())
        )

        new_status = st.selectbox(
            "Set camera status",
            ["Online", "Offline"]
        )

        if st.button("Update Camera Status"):
            st.session_state.camera_status[selected_camera] = (
                new_status == "Online"
            )
            st.success(f"{selected_camera} updated.")
            st.rerun()

    st.markdown("---")

    chart1, chart2 = st.columns(2)

    with chart1:
        section("📈 Weekly Accident Trends")

        trend = pd.DataFrame({
            "Day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            "Incidents": [3, 5, 2, 7, 4, 8, 5]
        }).set_index("Day")

        st.line_chart(trend, height=230)

    with chart2:
        section("📊 Incident Distribution")

        distribution = pd.DataFrame({
            "Type": [
                "Vehicle collision",
                "Road obstruction",
                "Possible accident",
                "Other"
            ],
            "Count": [8, 5, 4, 3]
        }).set_index("Type")

        st.bar_chart(distribution, height=230)

    section("📋 Recent Incident Records")

    if timeline:
        incident_df = pd.DataFrame([
            {
                "Incident ID": item["incident_id"],
                "Camera": item["camera_name"],
                "Event": item["event_type"],
                "Location": item["location"],
                "Timestamp": item["timestamp"],
                "Suspect Vehicles": ", ".join(
                    map(str, item["suspect_vehicle_ids"])
                ),
                "Email Status": item["email_status"],
                "Review Status": item["status"]
            }
            for item in timeline
        ])

        st.dataframe(
            incident_df,
            use_container_width=True,
            hide_index=True
        )

        incident_ids = [
            item["incident_id"] for item in timeline
        ]

        chosen_id = st.selectbox(
            "View incident details",
            incident_ids
        )

        chosen = next(
            item for item in timeline
            if item["incident_id"] == chosen_id
        )

        with st.expander("Selected incident details"):
            st.write("**Incident ID:**", chosen["incident_id"])
            st.write("**Camera:**", chosen["camera_name"])
            st.write("**Event:**", chosen["event_type"])
            st.write("**Location:**", chosen["location"])
            st.write("**Timestamp:**", chosen["timestamp"])
            st.write("**GPS:**", chosen["latitude"], chosen["longitude"])
            st.write("**Suspect Vehicles:**", chosen["suspect_vehicle_ids"])
            st.write("**Evidence:**", chosen["suspect_evidence"])
            st.write("**Email Status:**", chosen["email_status"])
            st.write("**Review Status:**", chosen["status"])

    else:
        st.info("No incidents are currently stored in the database.")


# =========================================================
# 7. LIVE ACCIDENT DETECTION
# =========================================================

elif selected_page == "Live Accident Detection":

    header(
        "LIVE ACCIDENT DETECTION",
        "CCTV video evidence and accident analysis demonstration"
    )

    demo_notice()

    section("🎥 Upload Surveillance Video")

    video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "mov", "avi", "mkv"]
    )

    if video:
        st.video(video)
        st.success(f"Uploaded: {video.name}")

        if st.button("Run Demo Detection", use_container_width=True):
            st.session_state.demo_detection = True
            st.success("Demonstration analysis completed.")

    if st.session_state.demo_detection:
        a, b, c = st.columns(3)
        a.metric("Detection", "Possible Accident")
        b.metric("Confidence", "94%")
        c.metric("Evidence", "Review Required")

        st.markdown("""
        <div class="rw-alert">
            <h3>⚠️ Possible Vehicle Collision</h3>
            <p>Vehicle tracking: Demonstration output</p>
            <p>Dust / smoke evidence: Simulated</p>
            <p>Incident status: Requires human review</p>
        </div>
        """, unsafe_allow_html=True)

    section("Detection Workflow")

    steps = [
        "Upload CCTV footage",
        "Analyze video frames",
        "Detect and track vehicles",
        "Check for accident-related evidence",
        "Create an incident candidate",
        "Send the candidate for human review"
    ]

    for i, step in enumerate(steps, 1):
        st.markdown(
            f'<div class="rw-card"><b style="color:#22d9ff;">'
            f'STEP {i}</b><br>{esc(step)}</div>',
            unsafe_allow_html=True
        )

    st.warning(
        "Actual YOLO inference and vehicle tracking are not connected."
    )


# =========================================================
# 8. ACCIDENT EVENT TIMELINE
# =========================================================

elif selected_page == "Accident Event Timeline":

    header(
        "ACCIDENT EVENT TIMELINE",
        "Record and review incident event sequences"
    )

    # Manual entries are kept separate from AI detections.
    if "manual_timeline" not in st.session_state:
        st.session_state.manual_timeline = []

    with st.form("timeline_form"):
        st.subheader("Add Manual Incident Record")

        col1, col2 = st.columns(2)

        with col1:
            location = st.text_input("Location")
            event = st.selectbox(
                "Event type",
                [
                    "Vehicle collision",
                    "Road obstruction",
                    "Possible accident",
                    "Vehicle breakdown",
                    "Other"
                ]
            )

        with col2:
            event_time = st.time_input("Event time")
            status = st.selectbox(
                "Review status",
                ["Requires review", "Under review", "Reviewed"]
            )

        submitted = st.form_submit_button("Add Manual Event")

        if submitted:
            if location.strip():
                new_id = (
                    f"MANUAL-{len(st.session_state.manual_timeline) + 1}"
                )

                st.session_state.manual_timeline.append({
                    "id": new_id,
                    "time": event_time.strftime("%I:%M %p"),
                    "location": location.strip(),
                    "event": event,
                    "status": status,
                    "source": "Manual entry"
                })

                st.success("Manual incident record added.")
            else:
                st.error("Enter a location.")

    # Load actual records from the shared database.
    try:
        detected_incidents = get_incidents()
    except Exception as error:
        st.error(f"Unable to load incident database: {error}")
        detected_incidents = []

    section("AI-Detected Incident History")

    if detected_incidents:
        detected_df = pd.DataFrame([
            {
                "Incident ID": item["incident_id"],
                "Camera": item["camera_name"],
                "Event": item["event_type"],
                "Location": item["location"],
                "Timestamp": item["timestamp"],
                "Suspect Vehicles": ", ".join(
                    map(str, item["suspect_vehicle_ids"])
                ),
                "Email Status": item["email_status"],
                "Review Status": item["status"]
            }
            for item in detected_incidents
        ])

        st.dataframe(
            detected_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download AI Incident History CSV",
            detected_df.to_csv(index=False).encode("utf-8"),
            "RoadWatch_AI_Incidents.csv",
            "text/csv"
        )

        section("AI Incident Event Sequence")

        for item in detected_incidents:
            st.markdown(f"""
            <div class="rw-card">
                <b style="color:#22d9ff;">
                    {esc(item['incident_id'])}
                </b>
                <h4>{esc(item['event_type'] or 'Road Accident')}</h4>
                <p>Camera: {esc(item['camera_name'] or item['camera_id'])}</p>
                <p>Location: {esc(item['location'] or 'Unknown')}</p>
                <p>Time: {esc(item['timestamp'])}</p>
                <small>Email: {esc(item['email_status'])}</small>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.info("No AI-detected incidents have been recorded yet.")

    section("Manual Incident Records")

    manual_records = st.session_state.manual_timeline

    if manual_records:
        manual_df = pd.DataFrame(manual_records)

        st.dataframe(
            manual_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Manual Records CSV",
            manual_df.to_csv(index=False).encode("utf-8"),
            "RoadWatch_Manual_Records.csv",
            "text/csv"
        )
    else:
        st.info("No manual incident records have been added.")



# =========================================================
# 9. EMERGENCY CALL ASSISTANT
# =========================================================

elif selected_page == "Emergency Call Assistant":

    header(
        "EMERGENCY CALL ASSISTANT",
        "Generate structured emergency messages"
    )

    demo_notice()

    language = st.selectbox(
        "Choose language",
        ["English", "Kannada", "Hindi"]
    )

    location = st.text_input("Accident location")

    accident = st.selectbox(
        "Emergency type",
        [
            "Vehicle collision",
            "Two-wheeler accident",
            "Car accident",
            "Multiple vehicle accident",
            "Pedestrian accident",
            "Other emergency"
        ]
    )

    injured = st.selectbox(
        "Estimated injured people",
        ["Unknown", "1", "2", "3", "4", "5 or more"]
    )

    condition = st.selectbox(
        "Reported condition",
        [
            "Condition unknown",
            "Person conscious",
            "Person unconscious",
            "Visible injuries",
            "Multiple people injured"
        ]
    )

    if st.button("Generate Emergency Message"):
        if not location.strip():
            st.error("Enter the accident location.")
        else:
            messages = {
                "English": (
                    f"Hello, I am reporting a road accident at {location}. "
                    f"The incident type is {accident}. "
                    f"Estimated injured people: {injured}. "
                    f"Reported condition: {condition}. "
                    "Please arrange appropriate emergency assistance."
                ),
                "Kannada": (
                    f"ನಮಸ್ಕಾರ, {location} ನಲ್ಲಿ ರಸ್ತೆ ಅಪಘಾತ ಸಂಭವಿಸಿದೆ. "
                    f"ಅಪಘಾತದ ಪ್ರಕಾರ: {accident}. "
                    f"ಗಾಯಗೊಂಡವರ ಅಂದಾಜು ಸಂಖ್ಯೆ: {injured}. "
                    f"ವರದಿಯಾದ ಸ್ಥಿತಿ: {condition}. "
                    "ದಯವಿಟ್ಟು ಅಗತ್ಯ ತುರ್ತು ಸಹಾಯವನ್ನು ಕಳುಹಿಸಿ."
                ),
                "Hindi": (
                    f"नमस्ते, {location} पर सड़क दुर्घटना हुई है। "
                    f"दुर्घटना का प्रकार: {accident}। "
                    f"घायल लोगों की अनुमानित संख्या: {injured}। "
                    f"बताई गई स्थिति: {condition}। "
                    "कृपया आवश्यक आपातकालीन सहायता भेजें।"
                )
            }

            st.session_state.emergency_message = messages[language]

    if st.session_state.emergency_message:
        section("Generated Emergency Message")

        st.text_area(
            "Message",
            st.session_state.emergency_message,
            height=150
        )

        st.download_button(
            "⬇️ Download Message",
            st.session_state.emergency_message,
            "RoadWatch_Emergency_Message.txt",
            "text/plain"
        )

    st.warning(
        "This feature prepares a message only. It does not call or contact "
        "emergency services. In a real emergency in India, call 112."
    )


# =========================================================
# 10. FIRST RESPONDER GUIDANCE
# =========================================================

elif selected_page == "First Responder Guidance":

    header(
        "FIRST RESPONDER GUIDANCE",
        "Basic safety checklist for accident scenes"
    )

    demo_notice()

    language = st.selectbox(
        "Choose language",
        ["English", "Kannada", "Hindi"]
    )

    guidance = {
        "English": [
            "Ensure your own safety before approaching the scene.",
            "Contact emergency services and provide the exact location.",
            "Check for traffic, fire or electrical hazards.",
            "Do not move injured people unless there is immediate danger.",
            "Do not give food, water or medication to injured people.",
            "Keep the road clear and wait for trained responders."
        ],
        "Kannada": [
            "ಅಪಘಾತದ ಸ್ಥಳಕ್ಕೆ ಹೋಗುವ ಮೊದಲು ನಿಮ್ಮ ಸುರಕ್ಷತೆಯನ್ನು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ.",
            "ತುರ್ತು ಸೇವೆಗಳಿಗೆ ಕರೆ ಮಾಡಿ ನಿಖರವಾದ ಸ್ಥಳವನ್ನು ತಿಳಿಸಿ.",
            "ಸಂಚಾರ, ಬೆಂಕಿ ಅಥವಾ ವಿದ್ಯುತ್ ಅಪಾಯಗಳಿವೆಯೇ ಎಂದು ಗಮನಿಸಿ.",
            "ತಕ್ಷಣದ ಅಪಾಯವಿಲ್ಲದಿದ್ದರೆ ಗಾಯಾಳುಗಳನ್ನು ಸ್ಥಳಾಂತರಿಸಬೇಡಿ.",
            "ಗಾಯಾಳುಗಳಿಗೆ ಆಹಾರ, ನೀರು ಅಥವಾ ಔಷಧ ನೀಡಬೇಡಿ.",
            "ರಸ್ತೆಯನ್ನು ತೆರವಾಗಿರಿಸಿ ಮತ್ತು ತರಬೇತಿ ಪಡೆದ ಸಿಬ್ಬಂದಿಗಾಗಿ ಕಾಯಿರಿ."
        ],
        "Hindi": [
            "घटनास्थल पर जाने से पहले अपनी सुरक्षा सुनिश्चित करें।",
            "आपातकालीन सेवाओं को कॉल करें और सही स्थान बताएं।",
            "यातायात, आग या बिजली के खतरों की जांच करें।",
            "तत्काल खतरा न हो तो घायल लोगों को न हिलाएं।",
            "घायल लोगों को खाना, पानी या दवा न दें।",
            "सड़क खाली रखें और प्रशिक्षित बचाव दल का इंतजार करें।"
        ]
    }

    section("🚑 Safety Checklist")

    for i, step in enumerate(guidance[language], 1):
        st.markdown(f"""
        <div class="rw-card">
            <div style="color:#22d9ff;font-weight:900;">STEP {i}</div>
            <p>{esc(step)}</p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "General safety information only. Follow emergency operators "
        "and trained responders."
    )


# =========================================================
# 11. BLACKSPOT ANALYZER
# =========================================================

elif selected_page == "Blackspot Analyzer":

    header(
        "BLACKSPOT ANALYZER",
        "Identify locations with repeated accident reports"
    )

    demo_notice()

    with st.form("blackspot_form"):
        location = st.text_input("Location name")
        incidents = st.number_input(
            "Number of incidents",
            min_value=1,
            max_value=10000,
            value=1
        )

        submitted = st.form_submit_button("Add Location")

        if submitted:
            if location.strip():
                st.session_state.blackspots.append({
                    "location": location.strip(),
                    "incidents": int(incidents)
                })
                st.success("Location added.")
            else:
                st.error("Enter a location.")

    threshold = st.slider(
        "Blackspot classification threshold",
        min_value=1,
        max_value=20,
        value=5
    )

    data = pd.DataFrame(st.session_state.blackspots)

    selected = data[data["incidents"] >= threshold].sort_values(
        "incidents", ascending=False
    )

    a, b = st.columns(2)
    a.metric("Locations Analyzed", len(data))
    b.metric("Potential Blackspots", len(selected))

    section("📊 Incident Frequency")
    st.bar_chart(data.set_index("location")["incidents"])

    section("🚨 Potential Blackspots")

    st.dataframe(
        selected,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Blackspot Data",
        data.to_csv(index=False).encode("utf-8"),
        "RoadWatch_Blackspots.csv",
        "text/csv"
    )

    st.caption(
        "Sample records are illustrative. Real analysis requires "
        "verified incident records and location data."
    )


# =========================================================
# 12. EVIDENCE INTEGRITY
# =========================================================

elif selected_page == "Evidence Integrity":

    header(
        "EVIDENCE INTEGRITY",
        "Generate and verify SHA-256 evidence fingerprints"
    )

    demo_notice()

    evidence = st.file_uploader(
        "Upload an evidence file",
        type=["jpg", "jpeg", "png", "mp4", "pdf", "txt", "docx"]
    )

    if evidence:
        content = evidence.getvalue()
        digest = hashlib.sha256(content).hexdigest()

        st.markdown('<div class="rw-card">', unsafe_allow_html=True)
        st.write("**Filename:**", evidence.name)
        st.write("**Size:**", f"{len(content):,} bytes")
        st.write("**SHA-256:**")
        st.code(digest)
        st.markdown('</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Register Hash"):
                st.session_state.evidence_registry[evidence.name] = digest
                st.session_state.audit_log.append({
                    "Action": "Registered",
                    "File": evidence.name,
                    "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                })
                st.success("Hash registered for this session.")

        with col2:
            if st.button("Verify File"):
                registered = st.session_state.evidence_registry.get(
                    evidence.name
                )

                if registered is None:
                    st.warning("No registered hash for this filename.")
                elif registered == digest:
                    st.success("Verification passed: hashes match.")
                else:
                    st.error("Verification failed: file has changed.")

    section("📋 Evidence Registry")

    if st.session_state.evidence_registry:
        df = pd.DataFrame([
            {"Filename": k, "SHA-256": v}
            for k, v in st.session_state.evidence_registry.items()
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No evidence registered yet.")

    section("🧾 Audit Log")

    if st.session_state.audit_log:
        st.dataframe(
            pd.DataFrame(st.session_state.audit_log),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No audit events yet.")

    st.warning(
        "The registry is session-based and not permanent tamper-proof "
        "storage. A real evidence chain requires secure persistent storage."
    )


# =========================================================
# 13. ACCIDENT EVIDENCE REPORT
# =========================================================

elif selected_page == "Accident Evidence Report":

    header(
        "ACCIDENT EVIDENCE REPORT",
        "Generate a downloadable accident evidence summary"
    )

    demo_notice()

    with st.form("report_form"):
        location = st.text_input("Accident location")
        incident_date = st.date_input("Incident date", value=date.today())
        incident_time = st.time_input("Incident time")
        event = st.selectbox(
            "Incident type",
            [
                "Vehicle collision",
                "Two-wheeler accident",
                "Car accident",
                "Pedestrian accident",
                "Road obstruction",
                "Other"
            ]
        )
        vehicles = st.text_input("Vehicles involved")
        result = st.selectbox(
            "Detection result",
            ["Possible accident", "Confirmed by reviewer", "Requires review"]
        )
        description = st.text_area("Incident description")
        notes = st.text_area("Additional notes")

        generate = st.form_submit_button("Generate PDF Report")

        if generate:
            if not location.strip():
                st.error("Enter the location.")
            else:
                details = {
                    "Location": location,
                    "Date": str(incident_date),
                    "Time": incident_time.strftime("%I:%M %p"),
                    "Incident type": event,
                    "Vehicles": vehicles,
                    "Detection result": result,
                    "Description": description,
                    "Additional notes": notes,
                    "Generated": datetime.now().strftime("%d-%m-%Y %I:%M %p")
                }

                st.session_state.generated_report = make_pdf(
                    "Accident Evidence Report",
                    details
                )

                st.success("PDF report created.")

    if st.session_state.generated_report:
        st.download_button(
            "⬇️ Download PDF Report",
            st.session_state.generated_report,
            "RoadWatch_Accident_Report.pdf",
            "application/pdf",
            use_container_width=True
        )

    st.caption(
        "Demonstration report only. Not an official police or insurance report."
    )


# =========================================================
# 14. IMPACT ZONE VISUALIZER
# =========================================================

elif selected_page == "Impact Zone Visualizer":

    header(
        "IMPACT ZONE VISUALIZER",
        "Create a schematic illustration of accident safety zones"
    )

    demo_notice()

    impact = st.slider(
        "Inner impact zone radius",
        20, 100, 40
    )

    caution = st.slider(
        "Middle caution zone radius",
        60, 160, 100
    )

    observation = st.slider(
        "Outer observation zone radius",
        120, 220, 160
    )

    if not impact < caution < observation:
        st.error(
            "Set the radii in increasing order: "
            "Impact < Caution < Observation."
        )
    else:
        size = 600
        center = (300, 300)

        image = Image.new("RGB", (size, size), "#071522")
        draw = ImageDraw.Draw(image)

        scale = 1.25

        for radius, fill, outline in [
            (observation, "#153b57", "#35a9ed"),
            (caution, "#75501a", "#ffc44f"),
            (impact, "#772b37", "#ff6478")
        ]:
            r = int(radius * scale)
            draw.ellipse(
                (
                    center[0] - r,
                    center[1] - r,
                    center[0] + r,
                    center[1] + r
                ),
                fill=fill,
                outline=outline,
                width=5
            )

        draw.ellipse(
            (291, 291, 309, 309),
            fill="white"
        )

        draw.text(
            (265, 270),
            "INCIDENT",
            fill="white"
        )

        st.image(
            image,
            caption="Schematic accident impact zones",
            use_container_width=True
        )

        st.markdown("""
        <div class="rw-card">
            <p><span style="color:#ff6478;">🔴</span>
            <b>Impact zone:</b> Inner area</p>
            <p><span style="color:#ffc44f;">🟡</span>
            <b>Caution zone:</b> Middle area</p>
            <p><span style="color:#35a9ed;">🔵</span>
            <b>Observation zone:</b> Outer area</p>
        </div>
        """, unsafe_allow_html=True)

        output = io.BytesIO()
        image.save(output, format="PNG")

        st.download_button(
            "⬇️ Download Zone Diagram",
            output.getvalue(),
            "RoadWatch_Impact_Zone.png",
            "image/png"
        )

    st.warning(
        "Schematic only. This does not calculate real impact distances "
        "or define actual evacuation boundaries."
    )



# =========================================================
# 16. LIVE CAMERA MONITORING
# =========================================================

elif selected_page == "Live Camera Monitoring":

    header(
        "LIVE CAMERA MONITORING",
        "Original RoadWatch AI engine - live accident detection"
    )

    st.info(
        "The browser camera is processed by the original RoadWatch AI YOLO engine. "
        "Confirmed accident events are forwarded to the existing emergency workflow."
    )

    section("Camera Configuration")
    camera_col, status_col = st.columns([2, 1])

    with camera_col:
        st.markdown("""
        <div class="rw-info">
            <h3>ROADWATCH AI LIVE CAMERA</h3>
            <p>Start the camera and allow browser camera permission.</p>
            <p style="color:#49f0a2;">YOLO vehicle detection enabled</p>
        </div>
        """, unsafe_allow_html=True)

    with status_col:
        st.markdown("""
        <div class="rw-card">
            <div class="rw-label">AI DETECTION ENGINE</div>
            <div class="rw-value" style="font-size:17px;color:#49f0a2;">
                INTEGRATED
            </div>
            <small>Original engine and YOLO model</small>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    section("Live Detection Feed")
    st.caption("Press START to open the camera. The original engine will process and annotate the frames.")

    webrtc_streamer(
        key="roadwatch-ai-engine-camera",
        video_processor_factory=RoadWatchDashboardProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True
    )

    st.markdown("---")
    section("Detection and Alert Integration")
    st.info("Confirmed accident events are sent to the existing incident database and emergency workflow. Hospital lookup and email processing run in the background.")


# 15. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:18px;color:#7896aa;">
    <div style="font-size:20px;font-weight:900;color:#22d9ff;">
        ROADWATCH AI
    </div>
    Intelligent Traffic and Accident Monitoring System<br>
    <small>Futuristic Dashboard | Demonstration Build | Live Webcam Preview Enabled</small>
</div>
""", unsafe_allow_html=True)
