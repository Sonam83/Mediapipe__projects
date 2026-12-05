
"""
DRIVEGUARD AI — Driver Fatigue Detection & Bus Safety Monitoring
Run: streamlit run app.py

Local storage: SQLite (driveguard.db)
Optional shared storage: Supabase PostgreSQL.

Before real deployment, configure authentication and Supabase Row Level Security.
This is a research/demo decision-support prototype, not a certified vehicle safety system.
"""

import os
import csv
import io
import math
import sqlite3
import time
import uuid
import wave
import threading
import urllib.request

from pathlib import Path
from datetime import datetime, timezone
from collections import deque
from io import BytesIO

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from streamlit_autorefresh import st_autorefresh

from fleet_database import (
    initialize_fleet_database,
    get_all_buses,
    get_all_staff,
    get_all_routes,
    get_all_assignments,
    get_fleet_summary,
)

try:
    from supabase import create_client
except ImportError:
    create_client = None


# ============================================================
# 1. APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DriveGuard AI | Bus Safety",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "DRIVEGUARD AI"

DB_PATH = Path(__file__).parent / "driveguard.db"

MODEL_DIR = Path("models")

MODEL_PATH = MODEL_DIR / "face_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

NORMAL = "NORMAL"
DROWSY = "DROWSY"
CRITICAL = "CRITICAL"
NO_FACE = "NO FACE"

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ============================================================
# 2. UI THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --dg-bg: #0b1220;
    --dg-panel: #111d30;
    --dg-panel-2: #16263b;
    --dg-border: #263b52;
    --dg-text: #e8eef8;
    --dg-muted: #9aabc0;
    --dg-teal: #35c6b0;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--dg-bg); color: var(--dg-text); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 1.7rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { background: #101b2d; border-right: 1px solid #20334a; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c1cede; }

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #142b46 0%, #12394a 58%, #14534f 100%);
    border: 1px solid #2b5965;
    border-radius: 20px;
    padding: 25px 30px;
    margin: 0 0 26px 0;
    box-shadow: 0 14px 35px rgba(0,0,0,.18);
}
.hero h1 { color: #fff; font-size: 30px; font-weight: 800; letter-spacing: -.7px; margin: 0 0 8px 0; }
.hero .hero-subtitle { color: #d4e5ee; font-size: 14px; margin: 0 0 12px 0; }
.hero .hero-meta { color: #a9c8d2; font-size: 12px; margin: 0; letter-spacing: .2px; }
.hero-mark { color: #6ee7d1; font-weight: 700; }

h1, h2, h3 { letter-spacing: -.35px; }
h2 { margin-top: 1.2rem !important; }
h3 { color: #dce8f5 !important; }
[data-testid="stCaptionContainer"] { color: var(--dg-muted); }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14243a, #101d30);
    border: 1px solid var(--dg-border);
    border-radius: 14px;
    padding: 15px 17px;
}
[data-testid="stMetricLabel"] { color: #a9bbcf !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #f4f8ff !important; font-weight: 750; }
.metric-card {
    background: linear-gradient(145deg, #172940, #122137);
    border: 1px solid var(--dg-border);
    border-radius: 14px;
    padding: 16px 18px;
    min-height: 92px;
}
.metric-label { color: #a9bbcf; font-size: 11px; font-weight: 700; letter-spacing: .7px; }
.metric-value { color: #f7fbff; font-size: 25px; font-weight: 800; margin-top: 8px; }

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--dg-border);
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--dg-border) !important;
    border-radius: 14px !important;
    background: rgba(19, 34, 54, .42);
}
[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
    border-radius: 10px;
    min-height: 2.55rem;
    font-weight: 650;
    border: 1px solid #34516b;
    transition: all .18s ease;
}
div[data-testid="stButton"] button:hover, div[data-testid="stDownloadButton"] button:hover {
    border-color: var(--dg-teal);
    color: #78e4d4;
}
[data-testid="stRadio"] > div { gap: .45rem; }
[data-testid="stRadio"] label {
    background: #14243a;
    border: 1px solid #293e56;
    border-radius: 10px;
    padding: 7px 12px;
}
[data-testid="stExpander"] { border: 1px solid var(--dg-border); border-radius: 12px; }
hr { border-color: #26384d !important; }

.footer-card {
    background: #101c2d;
    border: 1px solid #24384e;
    border-radius: 14px;
    padding: 17px 20px;
    text-align: center;
    margin-top: 22px;
}
.footer-brand { color: #e8f1fb; font-size: 13px; font-weight: 800; letter-spacing: 1px; margin: 0 0 5px 0; }
.footer-tech { color: #9fb1c6; font-size: 11px; margin: 0; }
.footer-note { color: #8294aa; font-size: 11px; line-height: 1.6; text-align: center; margin: 10px auto 0 auto; max-width: 1050px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🚌 DRIVEGUARD AI</h1>
  <p class="hero-subtitle">Intelligent Driver Fatigue Detection &amp; Passenger Safety Monitoring</p>
  <p class="hero-meta"><span class="hero-mark">TRANSPORT OPERATIONS</span> &nbsp;·&nbsp; Driver Monitoring &nbsp;·&nbsp; Conductor Dashboard &nbsp;·&nbsp; Fleet Safety Reporting</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 3. GENERAL HELPERS / DATABASE
# ============================================================

def utc_now():

    return datetime.now(timezone.utc).isoformat()


def get_sqlite_connection():

    conn = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    conn.row_factory = sqlite3.Row

    return conn


def init_sqlite():

    with get_sqlite_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (

                incident_id TEXT PRIMARY KEY,

                session_id TEXT NOT NULL,

                event_no INTEGER NOT NULL,

                bus_number TEXT,

                route_name TEXT,

                driver_id TEXT,

                started_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                resolved_at TEXT,

                fatigue_level TEXT NOT NULL,

                incident_status TEXT NOT NULL,

                ear REAL,

                perclos REAL,

                eye_closure_seconds REAL,

                acknowledged INTEGER DEFAULT 0,

                acknowledged_by TEXT,

                acknowledged_at TEXT,

                message TEXT
            )
        """)

        conn.commit()


def get_supabase():

    if create_client is None:
        return None

    try:

        url = st.secrets.get(
            "SUPABASE_URL",
            os.getenv("SUPABASE_URL", "")
        )

        key = st.secrets.get(
            "SUPABASE_KEY",
            os.getenv("SUPABASE_KEY", "")
        )

        if url and key:

            return create_client(url, key)

    except Exception:

        return None

    return None


def save_local_incident(row):

    columns = [
        "incident_id",
        "session_id",
        "event_no",
        "bus_number",
        "route_name",
        "driver_id",
        "started_at",
        "updated_at",
        "resolved_at",
        "fatigue_level",
        "incident_status",
        "ear",
        "perclos",
        "eye_closure_seconds",
        "acknowledged",
        "acknowledged_by",
        "acknowledged_at",
        "message",
    ]

    values = [row.get(c) for c in columns]

    placeholders = ",".join(["?"] * len(columns))

    assignments = ",".join(
        f"{c}=excluded.{c}"
        for c in columns
        if c not in (
            "incident_id",
            "acknowledged",
            "acknowledged_by",
            "acknowledged_at"
        )
    )

    with get_sqlite_connection() as conn:

        conn.execute(
            f"""
            INSERT INTO incidents ({','.join(columns)})
            VALUES ({placeholders})

            ON CONFLICT(incident_id)
            DO UPDATE SET {assignments}
            """,
            values,
        )

        conn.commit()


def fetch_local_incidents(limit=1000):

    with get_sqlite_connection() as conn:

        rows = conn.execute(
            """
            SELECT *
            FROM incidents
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [dict(row) for row in rows]


def fetch_incidents(supabase, limit=1000):

    if supabase is not None:

        try:

            result = (
                supabase.table("incidents")
                .select("*")
                .order("started_at", desc=True)
                .limit(limit)
                .execute()
            )

            return result.data or []

        except Exception as exc:

            st.warning(
                f"Cloud database read failed; showing local records. {exc}"
            )

    return fetch_local_incidents(limit)


def sync_incident_to_cloud(supabase, row):

    if supabase is None:

        return False, "Supabase is not configured."

    try:

        supabase.table("incidents").upsert(
            row,
            on_conflict="incident_id"
        ).execute()

        return True, ""

    except Exception as exc:

        return False, str(exc)


# Initialize existing incident storage and new fleet storage.
init_sqlite()

initialize_fleet_database()

supabase = get_supabase()


# ============================================================
# 4. MEDIAPIPE MODEL DOWNLOAD
# ============================================================

@st.cache_resource
def ensure_face_model():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MODEL_PATH.exists():

        try:

            urllib.request.urlretrieve(
                MODEL_URL,
                str(MODEL_PATH)
            )

        except Exception as exc:

            raise RuntimeError(
                "Could not download face_landmarker.task. "
                "Place the model inside models/face_landmarker.task. "
                f"Download error: {exc}"
            )

    return str(MODEL_PATH)


# ============================================================
# 5. FACIAL MEASUREMENTS
# ============================================================

def distance(a, b):

    return math.hypot(
        a.x - b.x,
        a.y - b.y
    )


def calculate_ear(landmarks, indices):

    p = [landmarks[i] for i in indices]

    horizontal = distance(p[0], p[3])

    if horizontal <= 1e-8:

        return 0.0

    return (
        distance(p[1], p[5]) +
        distance(p[2], p[4])
    ) / (2.0 * horizontal)


def calculate_mar(landmarks):

    horizontal = distance(
        landmarks[78],
        landmarks[308]
    )

    if horizontal <= 1e-8:

        return 0.0

    return distance(
        landmarks[13],
        landmarks[14]
    ) / horizontal


def get_blink_scores(result):

    left, right = 0.0, 0.0

    if result.face_blendshapes:

        for category in result.face_blendshapes[0]:

            if category.category_name == "eyeBlinkLeft":

                left = category.score

            elif category.category_name == "eyeBlinkRight":

                right = category.score

    return left, right


# ============================================================
# 6. AUDIO ALERT
# ============================================================

def make_beep_wav():

    rate = 22050

    duration = 0.42

    frequency = 950

    t = np.arange(
        int(rate * duration)
    ) / rate

    signal = 0.28 * np.sin(
        2 * np.pi * frequency * t
    )

    samples = np.int16(
        signal * 32767
    )

    buffer = BytesIO()

    with wave.open(buffer, "wb") as wav:

        wav.setnchannels(1)

        wav.setsampwidth(2)

        wav.setframerate(rate)

        wav.writeframes(samples.tobytes())

    return buffer.getvalue()


# ============================================================
# 7. DRIVER MONITORING ENGINE
# ============================================================

class DriveGuardProcessor(VideoProcessorBase):

    def __init__(self, config):

        self.config = config

        self.lock = threading.Lock()

        options = mp.tasks.vision.FaceLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=ensure_face_model()
            ),

            running_mode=mp.tasks.vision.RunningMode.VIDEO,

            num_faces=1,

            output_face_blendshapes=True,

            min_face_detection_confidence=0.5,

            min_face_presence_confidence=0.5,

            min_tracking_confidence=0.5,
        )

        self.detector = (
            mp.tasks.vision.FaceLandmarker
            .create_from_options(options)
        )

        self.last_timestamp_ms = 0

        self.last_frame_time = None

        self.eye_closed_since = None

        self.samples = deque()

        self.state = NO_FACE

        self.ear = 0.0

        self.mar = 0.0

        self.perclos = 0.0

        self.eye_duration = 0.0

        self.yawning = False

        self.eye_closed = False

        self.events = deque(maxlen=30)

        self.incidents = []

        self.active_incident_id = None

        self.event_no = 0

        self.revision = 0


    def snapshot(self):

        with self.lock:

            active = None

            if self.active_incident_id:

                active = next(
                    (
                        dict(x)
                        for x in self.incidents
                        if x["incident_id"] == self.active_incident_id
                    ),
                    None,
                )

            latest = (
                dict(self.incidents[-1])
                if self.incidents
                else None
            )

            return {

                "state": self.state,

                "ear": self.ear,

                "mar": self.mar,

                "perclos": self.perclos,

                "eye_duration": self.eye_duration,

                "eye_closed": self.eye_closed,

                "yawning": self.yawning,

                "events": list(self.events),

                "active_incident": active,

                "latest_incident": latest,

                "revision": self.revision,
            }


    def add_event(self, state, message):

        self.events.append({

            "time": datetime.now().strftime("%H:%M:%S"),

            "state": state,

            "message": message,

        })


    def start_incident(self, state, ear, perclos, duration):

        self.event_no += 1

        incident = {

            "incident_id": f"DG-{uuid.uuid4().hex[:12].upper()}",

            "session_id": self.config["session_id"],

            "event_no": self.event_no,

            "bus_number": self.config["bus_number"],

            "route_name": self.config["route_name"],

            "driver_id": self.config["driver_id"],

            "started_at": utc_now(),

            "updated_at": utc_now(),

            "resolved_at": None,

            "fatigue_level": state,

            "incident_status": "ACTIVE",

            "ear": float(ear),

            "perclos": float(perclos),

            "eye_closure_seconds": float(duration),

            "acknowledged": False,

            "acknowledged_by": None,

            "acknowledged_at": None,

            "message": "Sustained eye closure detected",

        }

        self.incidents.append(incident)

        self.active_incident_id = incident["incident_id"]

        self.add_event(
            state,
            "Fatigue incident created"
        )

        self.revision += 1


    def update_fatigue_state(
        self,
        state,
        ear,
        perclos,
        duration
    ):

        now = utc_now()

        active = None

        if self.active_incident_id:

            active = next(
                (
                    x for x in self.incidents
                    if x["incident_id"] == self.active_incident_id
                ),
                None,
            )

        if state in (DROWSY, CRITICAL) and active is None:

            self.start_incident(
                state,
                ear,
                perclos,
                duration
            )

            active = self.incidents[-1]

        if active is not None and state in (DROWSY, CRITICAL):

            changed = active["fatigue_level"] != state

            active.update({

                "updated_at": now,

                "fatigue_level": state,

                "ear": float(ear),

                "perclos": float(perclos),

                "eye_closure_seconds": float(duration),

                "message": (
                    "Critical prolonged eye closure — urgent intervention"
                    if state == CRITICAL
                    else "Sustained eye closure — driver warning"
                ),

            })

            if changed:

                self.add_event(
                    state,
                    f"Incident escalated to {state}"
                )

            self.revision += 1

        elif active is not None and state == NORMAL:

            active.update({

                "updated_at": now,

                "resolved_at": now,

                "incident_status": "WARNING_CONDITION_CLEARED",

                "ear": float(ear),

                "perclos": float(perclos),

                "eye_closure_seconds": float(duration),

                "message": (
                    "Eye-closure warning condition cleared; "
                    "conductor review may still be required"
                ),

            })

            self.add_event(
                NORMAL,
                "Warning condition cleared"
            )

            self.active_incident_id = None

            self.revision += 1


    def process_bgr_frame(self, image):

        image = cv2.resize(
            image,
            (640, 480)
        )

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb

        )

        timestamp_ms = max(
            int(time.monotonic() * 1000),
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        now = time.monotonic()

        if not result.face_landmarks:

            with self.lock:

                self.state = NO_FACE

                self.eye_closed = False

                self.yawning = False

                self.eye_duration = 0.0

                self.eye_closed_since = None

                self.last_frame_time = now

            cv2.putText(
                image,
                "MONITORING UNAVAILABLE - FACE NOT DETECTED",
                (12, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24"
            )

        landmarks = result.face_landmarks[0]

        ear = (
            calculate_ear(landmarks, LEFT_EYE) +
            calculate_ear(landmarks, RIGHT_EYE)
        ) / 2.0

        left_blink, right_blink = get_blink_scores(result)

        eye_closed = (
            ear < self.config["ear_threshold"]
            or (
                left_blink > 0.65
                and right_blink > 0.65
            )
        )

        mar = calculate_mar(landmarks)

        yawning = mar > self.config["mar_threshold"]

        if eye_closed:

            if self.eye_closed_since is None:

                self.eye_closed_since = now

            eye_duration = now - self.eye_closed_since

        else:

            self.eye_closed_since = None

            eye_duration = 0.0

        delta = (
            0.0
            if self.last_frame_time is None
            else min(max(now - self.last_frame_time, 0.0), 0.2)
        )

        self.last_frame_time = now

        self.samples.append(
            (now, eye_closed, delta)
        )

        window = self.config["perclos_window"]

        while (
            self.samples
            and now - self.samples[0][0] > window
        ):

            self.samples.popleft()

        observed = sum(
            x[2] for x in self.samples
        )

        closed = sum(
            x[2] for x in self.samples if x[1]
        )

        perclos = (
            closed / observed * 100.0
            if observed > 0
            else 0.0
        )

        if eye_duration >= self.config["critical_seconds"]:

            state = CRITICAL

        elif eye_duration >= self.config["drowsy_seconds"]:

            state = DROWSY

        else:

            state = NORMAL

        with self.lock:

            self.update_fatigue_state(
                state,
                ear,
                perclos,
                eye_duration
            )

            self.state = state

            self.ear = ear

            self.mar = mar

            self.perclos = perclos

            self.eye_duration = eye_duration

            self.eye_closed = eye_closed

            self.yawning = yawning

        h, w, _ = image.shape

        for idx in LEFT_EYE + RIGHT_EYE:

            pt = landmarks[idx]

            cv2.circle(
                image,
                (int(pt.x * w), int(pt.y * h)),
                2,
                (0, 255, 255),
                -1
            )

        colors = {

            NORMAL: (50, 210, 100),

            DROWSY: (0, 180, 255),

            CRITICAL: (40, 40, 255),

        }

        color = colors[state]

        cv2.rectangle(
            image,
            (0, 0),
            (w, 170),
            (12, 20, 35),
            -1
        )

        lines = [

            (f"STATUS: {state}", 0.8, color),

            (
                f"EAR: {ear:.3f}    MAR: {mar:.3f}",
                0.58,
                (255, 255, 255)
            ),

            (
                f"PERCLOS: {perclos:.1f}%    EYE CLOSURE: {eye_duration:.1f}s",
                0.55,
                (255, 255, 255)
            ),

        ]

        for i, (label, scale, line_color) in enumerate(lines):

            cv2.putText(
                image,
                label,
                (14, 35 + i * 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                line_color,
                2,
                cv2.LINE_AA
            )

        if yawning:

            cv2.putText(
                image,
                "POSSIBLE YAWNING (SUPPORTING SIGNAL)",
                (14, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 165, 255),
                2,
                cv2.LINE_AA
            )

        return image


    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        processed_image = self.process_bgr_frame(image)

        return av.VideoFrame.from_ndarray(
            processed_image,
            format="bgr24"
        )


    def on_ended(self):

        try:

            self.detector.close()

        except Exception:

            pass

# ============================================================
# 8. SIDEBAR INPUTS / SESSION
# ============================================================

st.sidebar.title("DRIVEGUARD AI")

page = st.sidebar.radio(
    "Main Navigation",
    [
        "Transport Department",
        "Driver Monitoring",
        "Conductor Dashboard",
    ],
    index=0,
)

# Release the Android camera if the user leaves Driver Monitoring.
if page != "Driver Monitoring" and st.session_state.get("driveguard_ip_connected", False):
    ip_capture = st.session_state.driveguard_ip_capture
    if ip_capture is not None:
        ip_capture.release()

    ip_processor = st.session_state.driveguard_ip_processor
    if ip_processor is not None:
        ip_processor.on_ended()

    st.session_state.driveguard_ip_capture = None
    st.session_state.driveguard_ip_processor = None
    st.session_state.driveguard_ip_connected = False
    st.session_state.driveguard_ip_failures = 0

st.sidebar.markdown("---")

st.sidebar.subheader("Assigned Trip")

trip_options = get_all_assignments()

trip_labels = {
    (
        f"{trip['assignment_id']} | "
        f"{trip['bus_number']} | "
        f"{trip['route_name']} | "
        f"{trip['departure_time']}"
    ): trip

    for trip in trip_options
}

if trip_labels:

    selected_trip_label = st.sidebar.selectbox(
        "Select scheduled trip",
        list(trip_labels.keys()),
    )

    selected_trip = trip_labels[selected_trip_label]

    bus_number = selected_trip["bus_number"]

    route_name = selected_trip["route_name"]

    driver_id = selected_trip["driver_id"]

    operator_id = selected_trip["conductor_id"]

    st.sidebar.caption(
        f"Driver: {selected_trip['driver_name']}\n"
        f"Conductor: {selected_trip['conductor_name']}"
    )

else:

    selected_trip = None

    bus_number = "UNASSIGNED"

    route_name = "No scheduled route"

    driver_id = "UNASSIGNED"

    operator_id = "UNASSIGNED"

    st.sidebar.warning(
        "No trip assignments are available for today."
    )


st.sidebar.markdown("---")

st.sidebar.subheader("Detection Calibration")

ear_threshold = st.sidebar.slider(
    "EAR threshold",
    0.15,
    0.30,
    0.21,
    0.01
)

drowsy_seconds = st.sidebar.slider(
    "Drowsy threshold (seconds)",
    0.5,
    4.0,
    1.5,
    0.5
)

critical_seconds = st.sidebar.slider(
    "Critical threshold (seconds)",
    2.0,
    8.0,
    3.0,
    0.5
)

perclos_window = st.sidebar.select_slider(
    "PERCLOS window (seconds)",
    options=[15, 30, 45, 60, 90],
    value=60
)

st.sidebar.caption(
    "Thresholds are demonstration defaults and require validation."
)


if "driveguard_session_id" not in st.session_state:

    st.session_state.driveguard_session_id = str(uuid.uuid4())


if "synced_revisions" not in st.session_state:

    st.session_state.synced_revisions = {}


if "last_beep" not in st.session_state:

    st.session_state.last_beep = 0.0


# Android IP Webcam session resources.
st.session_state.setdefault("driveguard_ip_capture", None)
st.session_state.setdefault("driveguard_ip_processor", None)
st.session_state.setdefault("driveguard_ip_connected", False)
st.session_state.setdefault("driveguard_ip_failures", 0)
st.session_state.setdefault("driveguard_ip_url", "")


if supabase:

    st.sidebar.success("Cloud database: connected")

else:

    st.sidebar.warning(
        "Cloud database: not configured (local SQLite active)"
    )


# ============================================================
# 9. REUSABLE DISPLAY / INCIDENT SYNC
# ============================================================

def metric_card(col, label, value):

    col.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def sync_snapshot(snapshot):

    """Persist incident snapshots locally and attempt cloud upsert."""

    incidents = []

    if snapshot.get("active_incident"):

        incidents.append(
            snapshot["active_incident"]
        )

    latest = snapshot.get("latest_incident")

    if latest and all(
        x["incident_id"] != latest["incident_id"]
        for x in incidents
    ):

        incidents.append(latest)

    for incident in incidents:

        save_local_incident(incident)

        revision_key = incident["incident_id"]

        last_revision = (
            st.session_state.synced_revisions.get(
                revision_key,
                -1
            )
        )

        revision = snapshot["revision"]

        if supabase and revision != last_revision:

            ok, error = sync_incident_to_cloud(
                supabase,
                incident
            )

            if ok:

                st.session_state.synced_revisions[
                    revision_key
                ] = revision

            else:

                st.warning(
                    f"Cloud sync pending; local record is saved. {error}"
                )


def show_audio_alert(state):

    """Browser autoplay may require user interaction."""

    if state not in (DROWSY, CRITICAL):

        return

    st.warning(
        "Audible driver warning active. "
        "If you cannot hear it, click the sound test below."
    )

    st.audio(
        make_beep_wav(),
        format="audio/wav",
        autoplay=True
    )


# ============================================================
# 10. DRIVER MONITORING PAGE
# ============================================================

if page == "Driver Monitoring":

    st.subheader("Live Driver Monitoring")

    st.write(
        "Start the camera and allow browser camera access. "
        "Keep the driver's face visible."
    )

    if selected_trip is None:

        st.warning(
            "Driver monitoring requires a scheduled trip assignment. "
            "Create or seed a trip in Transport Department first."
        )

        st.stop()

    st.info(
        f"Assigned trip: {selected_trip['assignment_id']} · "
        f"Bus: {bus_number} · "
        f"Route: {route_name} · "
        f"Driver: {selected_trip['driver_name']}"
    )

    try:

        ensure_face_model()

    except Exception as exc:

        st.error(str(exc))

        st.stop()

    if critical_seconds <= drowsy_seconds:

        st.error(
            "Critical threshold must be greater than "
            "the drowsy threshold."
        )

        st.stop()

    processor_config = {

        "session_id": st.session_state.driveguard_session_id,

        "bus_number": bus_number,

        "route_name": route_name,

        "driver_id": driver_id,

        "ear_threshold": ear_threshold,

        "drowsy_seconds": drowsy_seconds,

        "critical_seconds": critical_seconds,

        "perclos_window": perclos_window,

        "mar_threshold": 0.60,

    }

    camera_source = st.radio(
        "Camera source",
        ["Laptop Webcam", "Android IP Webcam"],
        horizontal=True,
        key="driveguard_camera_source",
    )

    if camera_source == "Laptop Webcam":

        # If the user switches back to the laptop, release any mobile stream.
        if st.session_state.driveguard_ip_connected:
            ip_capture = st.session_state.driveguard_ip_capture
            if ip_capture is not None:
                ip_capture.release()

            ip_processor = st.session_state.driveguard_ip_processor
            if ip_processor is not None:
                ip_processor.on_ended()

            st.session_state.driveguard_ip_capture = None
            st.session_state.driveguard_ip_processor = None
            st.session_state.driveguard_ip_connected = False
            st.session_state.driveguard_ip_failures = 0

        st.caption(
            "Use the computer's camera. Allow camera permission in your browser."
        )

        ctx = webrtc_streamer(

            key="driveguard-live-camera",

            mode=WebRtcMode.SENDRECV,

            rtc_configuration={

                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    }
                ]

            },

            video_processor_factory=lambda: DriveGuardProcessor(
                processor_config
            ),

            media_stream_constraints={

                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480}
                },

                "audio": False,

            },

            async_processing=True,

        )

        if ctx.state.playing:

            st_autorefresh(
                interval=1000,
                key="driver-page-refresh"
            )

        if ctx.video_processor:

            snapshot = ctx.video_processor.snapshot()

            sync_snapshot(snapshot)

        else:

            snapshot = {

                "state": NO_FACE,

                "ear": 0.0,

                "mar": 0.0,

                "perclos": 0.0,

                "eye_duration": 0.0,

                "eye_closed": False,

                "yawning": False,

                "events": [],

                "active_incident": None,

                "latest_incident": None,

                "revision": 0,

            }

    else:

        st.caption(
            "Connect your Android phone using the IP Webcam app. "
            "The phone and computer must be on the same Wi-Fi network."
        )

        st.text_input(
            "Android IP Webcam video URL",
            key="driveguard_ip_url",
            placeholder="http://192.168.1.5:8080/video",
            help=(
                "Copy the video stream URL shown by the IP Webcam app. "
                "Use the /video stream endpoint."
            ),
        )

        connect_col, stop_col = st.columns(2)

        with connect_col:
            connect_mobile = st.button(
                "📱 Connect Mobile Camera",
                type="primary",
                use_container_width=True,
                disabled=st.session_state.driveguard_ip_connected,
            )

        with stop_col:
            stop_mobile = st.button(
                "⏹ Disconnect Mobile Camera",
                use_container_width=True,
                disabled=not st.session_state.driveguard_ip_connected,
            )

        if connect_mobile:

            mobile_url = st.session_state.driveguard_ip_url.strip()

            if not mobile_url.lower().startswith(("http://", "https://")):
                st.error("Enter a valid HTTP or HTTPS video URL.")
            else:
                try:
                    mobile_capture = cv2.VideoCapture(mobile_url)

                    if not mobile_capture.isOpened():
                        mobile_capture.release()
                        st.error(
                            "Could not open the mobile camera stream. "
                            "Check the URL, phone connection and Wi-Fi network."
                        )
                    else:
                        st.session_state.driveguard_ip_capture = mobile_capture
                        st.session_state.driveguard_ip_processor = DriveGuardProcessor(
                            processor_config
                        )
                        st.session_state.driveguard_ip_connected = True
                        st.session_state.driveguard_ip_failures = 0
                        st.success("Mobile camera connected.")

                except Exception as exc:
                    st.error(f"Mobile camera connection failed: {exc}")

        if stop_mobile:

            mobile_capture = st.session_state.driveguard_ip_capture
            if mobile_capture is not None:
                mobile_capture.release()

            mobile_processor = st.session_state.driveguard_ip_processor
            if mobile_processor is not None:
                mobile_processor.on_ended()

            st.session_state.driveguard_ip_capture = None
            st.session_state.driveguard_ip_processor = None
            st.session_state.driveguard_ip_connected = False
            st.session_state.driveguard_ip_failures = 0
            st.info("Mobile camera disconnected.")

        if st.session_state.driveguard_ip_connected:

            st_autorefresh(
                interval=250,
                key="android-ip-camera-refresh"
            )

            mobile_capture = st.session_state.driveguard_ip_capture
            mobile_processor = st.session_state.driveguard_ip_processor

            if mobile_capture is not None and mobile_processor is not None:

                frame_ok, mobile_frame = mobile_capture.read()

                if frame_ok:

                    st.session_state.driveguard_ip_failures = 0

                    processed_frame = mobile_processor.process_bgr_frame(
                        mobile_frame
                    )

                    st.image(
                        processed_frame,
                        channels="BGR",
                        use_container_width=True,
                        caption="Live Android camera feed",
                    )

                    snapshot = mobile_processor.snapshot()
                    sync_snapshot(snapshot)

                else:

                    st.session_state.driveguard_ip_failures += 1

                    st.warning(
                        "Waiting for frames from the phone. "
                        "Keep IP Webcam running and check that the URL is correct."
                    )

                    snapshot = mobile_processor.snapshot()

                    if st.session_state.driveguard_ip_failures >= 12:
                        st.error(
                            "The mobile stream is not delivering video frames. "
                            "Disconnect and reconnect after checking the phone."
                        )

            else:

                snapshot = {
                    "state": NO_FACE,
                    "ear": 0.0,
                    "mar": 0.0,
                    "perclos": 0.0,
                    "eye_duration": 0.0,
                    "eye_closed": False,
                    "yawning": False,
                    "events": [],
                    "active_incident": None,
                    "latest_incident": None,
                    "revision": 0,
                }

        else:

            st.info(
                "Enter the video URL from the IP Webcam app, then select "
                "'Connect Mobile Camera'."
            )

            snapshot = {
                "state": NO_FACE,
                "ear": 0.0,
                "mar": 0.0,
                "perclos": 0.0,
                "eye_duration": 0.0,
                "eye_closed": False,
                "yawning": False,
                "events": [],
                "active_incident": None,
                "latest_incident": None,
                "revision": 0,
            }

    state = snapshot["state"]

    st.markdown("### Current Safety State")

    if state == NORMAL:

        st.success(
            "NORMAL — no sustained eye-closure warning currently detected."
        )

    elif state == DROWSY:

        st.warning(
            "DROWSY — driver warning and conductor check required."
        )

        show_audio_alert(state)

    elif state == CRITICAL:

        st.error(
            "CRITICAL — urgent conductor intervention "
            "and safe-stop procedure required."
        )

        show_audio_alert(state)

    else:

        st.info(
            "MONITORING UNAVAILABLE — camera stopped "
            "or driver's face not detected."
        )

    # A deliberate click helps satisfy browser audio policies.

    if st.button("🔊 Test driver alarm"):

        st.audio(
            make_beep_wav(),
            format="audio/wav",
            autoplay=True
        )

    st.markdown("### Live Measurements")

    c1, c2, c3, c4 = st.columns(4)

    metric_card(
        c1,
        "EYE ASPECT RATIO",
        f"{snapshot['ear']:.3f}"
    )

    metric_card(
        c2,
        "MOUTH ASPECT RATIO",
        f"{snapshot['mar']:.3f}"
    )

    metric_card(
        c3,
        "PERCLOS",
        f"{snapshot['perclos']:.1f}%"
    )

    metric_card(
        c4,
        "EYE CLOSURE",
        f"{snapshot['eye_duration']:.1f}s"
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Eye state**")

        if state == NO_FACE:

            st.info("Unavailable")

        elif snapshot["eye_closed"]:

            st.warning("Eyes currently appear closed")

        else:

            st.success("Eyes currently appear open")

    with c2:

        st.markdown("**Yawning indicator**")

        if snapshot["yawning"]:

            st.warning(
                "Possible yawn — supporting signal only"
            )

        else:

            st.success("No yawning indicator")

    st.markdown("### Session Event Timeline")

    if snapshot["events"]:

        for event in reversed(snapshot["events"][-12:]):

            st.write(
                f"{event['time']} · "
                f"**{event['state']}** · "
                f"{event['message']}"
            )

    else:

        st.info(
            "No fatigue events recorded in this session."
        )

    with st.expander("Response procedure"):

        st.markdown(
            "- **Drowsy:** audible driver warning; conductor checks "
            "the driver and follows the operator's procedure.\n"
            "- **Critical:** treat as urgent, contact the control room "
            "and arrange a safe stop at an appropriate location.\n"
            "- An acknowledged alert is not proof that the driver "
            "is safe to continue.\n"
            "- Camera or network failure must be treated as "
            "monitoring unavailable, not as a normal driver state."
        )

# ============================================================
# 11. CONDUCTOR DASHBOARD
# ============================================================

elif page == "Conductor Dashboard":

    st.subheader(
        "Conductor Dashboard — Alert & Incident Desk"
    )

    if selected_trip is not None:

        st.info(
            f"Assigned trip: {selected_trip['assignment_id']} · "
            f"Bus: {bus_number} · "
            f"Route: {route_name} · "
            f"Conductor: {selected_trip['conductor_name']}"
        )

    st.caption(
        "This view reads shared Supabase incidents when configured; "
        "otherwise it shows this device's local SQLite records."
    )

    st_autorefresh(
        interval=5000,
        key="conductor-auto-refresh"
    )

    rows = fetch_incidents(supabase)

    active_rows = [
        r for r in rows
        if r.get("incident_status") == "ACTIVE"
    ]

    st.metric(
        "Active incidents",
        len(active_rows)
    )

    if not rows:

        st.info(
            "No incidents recorded yet. "
            "Start a driver-monitoring session first."
        )

    for row in active_rows:

        with st.container(border=True):

            st.markdown(
                f"**{row.get('fatigue_level')} · "
                f"{row.get('bus_number')}**"
            )

            st.write(
                f"Route: {row.get('route_name')} · "
                f"Driver: {row.get('driver_id')}"
            )

            st.write(
                f"Started: {row.get('started_at')}"
            )

            st.write(
                f"Eye closure: "
                f"{float(row.get('eye_closure_seconds') or 0):.1f}s · "
                f"PERCLOS: "
                f"{float(row.get('perclos') or 0):.1f}%"
            )

            st.write(
                row.get("message", "Fatigue alert")
            )

            if row.get("acknowledged"):

                st.success(
                    f"Acknowledged by "
                    f"{row.get('acknowledged_by') or 'staff'}"
                )

            else:

                if st.button(
                    "Acknowledge alert",
                    key=f"ack-{row['incident_id']}",
                    type="primary"
                ):

                    try:

                        updates = {

                            "acknowledged": True,

                            "acknowledged_by": operator_id,

                            "acknowledged_at": utc_now(),

                        }

                        if supabase:

                            supabase.table("incidents").update(
                                updates
                            ).eq(
                                "incident_id",
                                row["incident_id"]
                            ).execute()

                        with get_sqlite_connection() as conn:

                            conn.execute(
                                """
                                UPDATE incidents

                                SET acknowledged = 1,
                                    acknowledged_by = ?,
                                    acknowledged_at = ?

                                WHERE incident_id = ?
                                """,

                                (
                                    operator_id,
                                    updates["acknowledged_at"],
                                    row["incident_id"]
                                )
                            )

                            conn.commit()

                        st.success(
                            "Alert acknowledgement saved."
                        )

                        st.rerun()

                    except Exception as exc:

                        st.error(
                            f"Acknowledgement could not be saved: {exc}"
                        )

    st.markdown("### Recent incidents")

    if rows:

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 12. TRANSPORT DEPARTMENT DASHBOARD
# ============================================================

elif page == "Transport Department":

    st.subheader("Transport Department")

    st.caption(
        "Central fleet administration: buses, staff, routes, "
        "schedules, trip assignments and safety incidents."
    )

    st_autorefresh(
        interval=15000,
        key="department-auto-refresh"
    )

    department_section = st.radio(

        "Transport Department Modules",

        [
            "Fleet Overview",
            "Bus Management",
            "Driver Management",
            "Conductor Management",
            "Route & Schedule Management",
            "Trip Assignments",
            "Incident Reports",
        ],

        horizontal=True,

        key="transport_department_section",

    )

    # --------------------------------------------------------
    # LOAD MASTER DATA
    # --------------------------------------------------------

    fleet_summary = get_fleet_summary()

    buses = get_all_buses()

    drivers = get_all_staff("Driver")

    conductors = get_all_staff("Conductor")

    routes = get_all_routes()

    assignments = get_all_assignments()


    # ========================================================
    # 12.1 FLEET OVERVIEW
    # ========================================================

    if department_section == "Fleet Overview":

        st.markdown("### Fleet Operations Overview")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Total buses",
            fleet_summary["total_buses"]
        )

        c2.metric(
            "Active buses",
            fleet_summary["active_buses"]
        )

        c3.metric(
            "Drivers",
            fleet_summary["total_drivers"]
        )

        c4.metric(
            "Conductors",
            fleet_summary["total_conductors"]
        )

        c5.metric(
            "Today's trips",
            fleet_summary["today_trips"]
        )

        st.markdown("### Today's Scheduled Trips")

        if assignments:

            trip_df = pd.DataFrame(assignments)

            display_cols = [

                "assignment_id",

                "bus_number",

                "route_name",

                "driver_name",

                "conductor_name",

                "departure_time",

                "expected_arrival_time",

                "status",

            ]

            st.dataframe(
                trip_df[display_cols],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No trips are scheduled for today."
            )

        st.markdown("### Fleet Availability")

        bus_df = pd.DataFrame(buses)

        if not bus_df.empty:

            st.dataframe(

                bus_df[[
                    "bus_number",
                    "registration_number",
                    "bus_model",
                    "bus_type",
                    "seating_capacity",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )


    # ========================================================
    # 12.2 BUS MANAGEMENT
    # ========================================================

    elif department_section == "Bus Management":

        st.markdown("### Bus Registry")

        st.caption(
            "Demonstration fleet records; "
            "these are fictional sample records."
        )

        if buses:

            bus_df = pd.DataFrame(buses)

            st.dataframe(

                bus_df[[
                    "bus_number",
                    "registration_number",
                    "bus_model",
                    "bus_type",
                    "seating_capacity",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )

        else:

            st.info("No bus records found.")


    # ========================================================
    # 12.3 DRIVER MANAGEMENT
    # ========================================================

    elif department_section == "Driver Management":

        st.markdown("### Driver Registry")

        if drivers:

            driver_df = pd.DataFrame(drivers)

            st.dataframe(

                driver_df[[
                    "staff_id",
                    "full_name",
                    "phone",
                    "license_number",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )

        else:

            st.info("No driver records found.")


    # ========================================================
    # 12.4 CONDUCTOR MANAGEMENT
    # ========================================================

    elif department_section == "Conductor Management":

        st.markdown("### Conductor Registry")

        if conductors:

            conductor_df = pd.DataFrame(conductors)

            st.dataframe(

                conductor_df[[
                    "staff_id",
                    "full_name",
                    "phone",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )

        else:

            st.info("No conductor records found.")


    # ========================================================
    # 12.5 ROUTE & SCHEDULE MANAGEMENT
    # ========================================================

    elif department_section == "Route & Schedule Management":

        st.markdown("### Routes and Schedules")

        if routes:

            route_df = pd.DataFrame(routes)

            st.dataframe(

                route_df[[
                    "route_id",
                    "route_name",
                    "origin",
                    "destination",
                    "distance_km",
                    "estimated_duration_minutes",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )

        else:

            st.info("No route records found.")


    # ========================================================
    # 12.6 TRIP ASSIGNMENTS
    # ========================================================

    elif department_section == "Trip Assignments":

        st.markdown(
            "### Trip-wise Bus and Staff Assignments"
        )

        st.caption(
            "Each scheduled trip links one bus, one driver, "
            "one conductor, one route and its departure/arrival times."
        )

        if assignments:

            assignment_df = pd.DataFrame(assignments)

            st.dataframe(

                assignment_df[[
                    "assignment_id",
                    "service_date",
                    "bus_number",
                    "route_name",
                    "driver_name",
                    "conductor_name",
                    "departure_time",
                    "expected_arrival_time",
                    "status"
                ]],

                use_container_width=True,

                hide_index=True,

            )

        else:

            st.info(
                "No trip assignments are available for today."
            )


    # ========================================================
    # 12.7 INCIDENT REPORTS
    # ========================================================

    elif department_section == "Incident Reports":

        st.markdown(
            "### Fleet Safety Incident Register"
        )

        rows = fetch_incidents(supabase)

        if not rows:

            st.info(
                "No fatigue incidents recorded yet."
            )

        else:

            df = pd.DataFrame(rows)

            total = len(df)

            critical = (
                int((df["fatigue_level"] == CRITICAL).sum())
                if "fatigue_level" in df
                else 0
            )

            active = (
                int((df["incident_status"] == "ACTIVE").sum())
                if "incident_status" in df
                else 0
            )

            acknowledged = (
                int(
                    df["acknowledged"]
                    .fillna(False)
                    .astype(bool)
                    .sum()
                )
                if "acknowledged" in df
                else 0
            )

            a, b, c, d = st.columns(4)

            a.metric("Total incidents", total)

            b.metric("Critical incidents", critical)

            c.metric("Active incidents", active)

            d.metric("Acknowledged", acknowledged)

            filtered = df.copy()

            if "bus_number" in df:

                bus_values = ["All"] + sorted(
                    df["bus_number"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                    .tolist()
                )

                bus_filter = st.selectbox(
                    "Filter by bus",
                    bus_values
                )

                if bus_filter != "All":

                    filtered = filtered[
                        filtered["bus_number"]
                        .fillna("Unknown")
                        .astype(str) == bus_filter
                    ]

            if "route_name" in df:

                route_values = ["All"] + sorted(
                    df["route_name"]
                    .fillna("Unknown")
                    .astype(str)
                    .unique()
                    .tolist()
                )

                route_filter = st.selectbox(
                    "Filter by route",
                    route_values
                )

                if route_filter != "All":

                    filtered = filtered[
                        filtered["route_name"]
                        .fillna("Unknown")
                        .astype(str) == route_filter
                    ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

            csv_data = filtered.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(

                "Download incident report (CSV)",

                data=csv_data,

                file_name="driveguard_incident_report.csv",

                mime="text/csv",

            )

            st.markdown("### Incidents by fatigue level")

            if "fatigue_level" in filtered.columns:

                st.bar_chart(
                    filtered["fatigue_level"].value_counts()
                )

            st.markdown("### Incidents by bus")

            if "bus_number" in filtered.columns:

                st.bar_chart(
                    filtered["bus_number"]
                    .fillna("Unknown")
                    .value_counts()
                )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown("""
<div class="footer-card">
  <p class="footer-brand">DRIVEGUARD AI</p>
  <p class="footer-tech">MediaPipe Tasks &nbsp;·&nbsp; OpenCV &nbsp;·&nbsp; Streamlit &nbsp;·&nbsp; WebRTC &nbsp;·&nbsp; SQLite &nbsp;·&nbsp; Supabase</p>
</div>
<p class="footer-note">Prototype for demonstration and research only. Not a certified vehicle safety system and does not control a vehicle. Detection thresholds require calibration and real-world validation. Follow the transport operator's approved safety procedures for every alert.</p>
""", unsafe_allow_html=True)
