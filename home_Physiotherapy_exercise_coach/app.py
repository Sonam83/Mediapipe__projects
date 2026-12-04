
import time
import json
import streamlit as st
import pandas as pd
import streamlit.components.v1 as components

from streamlit_webrtc import webrtc_streamer, WebRtcMode

from database import (
    initialize_database,
    get_patients,
    add_patient,
    save_prescription,
    get_active_prescription,
    get_all_prescriptions,
    save_session,
    get_session_history
)

from video_processor import ExerciseVideoProcessor


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Physiotherapy Exercise Coach",
    page_icon="🏥",
    layout="wide"
)


# --------------------------------------------------
# RAINBOW-INSPIRED STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8f9ff;
}

.rainbow-title {
    background: linear-gradient(
        90deg,
        #ff1744, #ff9100, #ffd600,
        #00c853, #2979ff, #d500f9
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 900;
}

.subtitle {
    color: #536078;
    font-size: 17px;
}

div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

.metric-card {
    background: linear-gradient(135deg, #e3f2fd, #f3e5f5);
    padding: 18px;
    border-radius: 14px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# INITIALIZE DATABASE AND SESSION STATE
# --------------------------------------------------

initialize_database()

if "saved_session_keys" not in st.session_state:
    st.session_state.saved_session_keys = set()

if "last_spoken_versions" not in st.session_state:
    st.session_state.last_spoken_versions = {}


# --------------------------------------------------
# COMMON HELPERS
# --------------------------------------------------

def page_title(title, subtitle):
    st.markdown(
        f'<h1 class="rainbow-title">{title}</h1>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<p class="subtitle">{subtitle}</p>',
        unsafe_allow_html=True
    )


def patient_selector(label="Select Patient"):
    patients = get_patients()

    if not patients:
        st.warning("No patients available.")
        return None

    names = [p["name"] for p in patients]

    selected_name = st.selectbox(
        label,
        names,
        key=label.replace(" ", "_")
    )

    return next(
        p for p in patients if p["name"] == selected_name
    )


def show_history(patient_id=None):
    history = get_session_history(patient_id)

    if not history:
        st.info("No exercise sessions recorded yet.")
        return

    df = pd.DataFrame(history)

    columns = [
        "patient_name",
        "exercise",
        "completed_reps",
        "target_reps",
        "duration_seconds",
        "session_date"
    ]

    df = df[columns].rename(columns={
        "patient_name": "Patient",
        "exercise": "Exercise",
        "completed_reps": "Completed Reps",
        "target_reps": "Target Reps",
        "duration_seconds": "Duration (seconds)",
        "session_date": "Session Date"
    })

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    total_sessions = len(history)
    total_reps = sum(x["completed_reps"] for x in history)

    col1, col2 = st.columns(2)

    col1.metric("Total Sessions", total_sessions)
    col2.metric("Total Repetitions", total_reps)


def show_voice_guidance(
    feedback,
    safety_message,
    auto_speak=False,
    speak_now=False,
    include_safety=False
):
    """
    Uses the browser's built-in speech synthesis.
    No additional Python audio package is required.
    """

    feedback_js = json.dumps(str(feedback))
    safety_js = json.dumps(str(safety_message))

    auto_js = json.dumps(bool(auto_speak))
    speak_js = json.dumps(bool(speak_now))
    safety_once_js = json.dumps(bool(include_safety))

    html_code = """
    <div style="
        font-family: Arial, sans-serif;
        padding: 8px;
        border-radius: 12px;
        background: #f1f5ff;
        text-align: center;
    ">
        <button id="speakButton" style="
            background: linear-gradient(90deg, #2979ff, #d500f9);
            color: white;
            border: none;
            padding: 12px 20px;
            border-radius: 9px;
            font-size: 15px;
            font-weight: bold;
            cursor: pointer;
        ">
            🔊 Speak Current Feedback
        </button>

        <p id="voiceStatus" style="
            color: #536078;
            font-size: 12px;
            margin-top: 8px;
        ">
            Voice guidance uses your browser's speech feature.
        </p>
    </div>

    <script>
        const feedback = __FEEDBACK__;
        const safetyMessage = __SAFETY__;
        const autoSpeak = __AUTO__;
        const speakNow = __SPEAK__;
        const includeSafety = __SAFETY_ONCE__;

        const button = document.getElementById("speakButton");
        const status = document.getElementById("voiceStatus");

        function speakGuidance() {
            if (!("speechSynthesis" in window)) {
                status.textContent =
                    "Speech synthesis is not supported by this browser.";
                return;
            }

            window.speechSynthesis.cancel();

            if (includeSafety) {
                const warning = new SpeechSynthesisUtterance(
                    safetyMessage
                );

                warning.rate = 0.9;
                window.speechSynthesis.speak(warning);
            }

            const message = new SpeechSynthesisUtterance(feedback);

            message.rate = 0.95;
            message.pitch = 1.0;

            window.speechSynthesis.speak(message);

            status.textContent = "🔊 Speaking exercise guidance...";
        }

        button.addEventListener("click", speakGuidance);

        if (autoSpeak || speakNow) {
            setTimeout(speakGuidance, 300);
        }
    </script>
    """

    html_code = (
        html_code
        .replace("__FEEDBACK__", feedback_js)
        .replace("__SAFETY__", safety_js)
        .replace("__AUTO__", auto_js)
        .replace("__SPEAK__", speak_js)
        .replace("__SAFETY_ONCE__", safety_once_js)
    )

    components.html(
        html_code,
        height=100
    )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown(
    '<h2 class="rainbow-title">Physio Coach</h2>',
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Doctor's Page",
        "Patient's Page",
        "Exercise Coach",
        "About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Home Physiotherapy & Exercise Form Coach")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    page_title(
        "🏥 Home Physiotherapy & Exercise Form Coach",
        "A smart platform connecting doctors and patients through guided home exercises."
    )

    st.image(
        "https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b?w=1200",
        use_container_width=True
    )

    st.markdown("## 🌈 Welcome!")

    st.write("""
    This application helps doctors prescribe home exercises and
    allows patients to perform those exercises with camera-based
    pose detection and repetition monitoring.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 👨‍⚕️ Doctor")
        st.write("Prescribe exercises and set repetition targets.")

    with col2:
        st.markdown("### 🧑 Patient")
        st.write("View assigned exercises and perform guided sessions.")

    with col3:
        st.markdown("### 📊 History")
        st.write("Review completed exercise sessions and progress.")

    st.markdown("---")

    st.markdown("### Supported exercises")

    ex1, ex2, ex3 = st.columns(3)

    ex1.markdown("🏋️ **Squats**")
    ex2.markdown("🙆 **Shoulder Raises**")
    ex3.markdown("🦵 **Seated Knee Extensions**")

    st.info(
        "Choose a page from the sidebar to explore the application."
    )


# --------------------------------------------------
# DOCTOR PAGE
# --------------------------------------------------

elif page == "Doctor's Page":

    page_title(
        "👨‍⚕️ Doctor Dashboard",
        "Manage patients, prescribe exercises and review patient progress."
    )

    doctor_section = st.radio(
        "Doctor Dashboard Sections",
        [
            "Patient Management",
            "Create Exercise Prescription",
            "Current Prescription",
            "All Patient Prescriptions",
            "Session History"
        ],
        horizontal=True,
        key="doctor_dashboard_section"
    )

    if doctor_section == "Patient Management":

        st.markdown("### 👥 Patient Management")

        with st.form("add_patient_form"):

            name = st.text_input("Patient Name")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=25
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female", "Other"]
            )

            submitted = st.form_submit_button("Add Patient")

            if submitted:

                if name.strip():

                    try:
                        add_patient(name, age, gender)

                        st.success("Patient added successfully!")
                        st.rerun()

                    except Exception:
                        st.error("This patient may already exist.")

                else:
                    st.warning("Please enter a patient name.")

        patients = get_patients()

        if patients:

            st.markdown("#### Registered Patients")

            st.dataframe(
                pd.DataFrame(patients)[
                    ["name", "age", "gender"]
                ].rename(
                    columns={
                        "name": "Patient",
                        "age": "Age",
                        "gender": "Gender"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )


    elif doctor_section == "Create Exercise Prescription":

        st.markdown("### 📝 Create Exercise Prescription")

        patient = patient_selector("Choose Patient for Prescription")

        if patient:

            with st.form("prescription_form"):

                exercise = st.selectbox(
                    "Select Exercise",
                    [
                        "Squats",
                        "Shoulder Raises",
                        "Seated Knee Extensions"
                    ]
                )

                target = st.number_input(
                    "Target Repetitions",
                    min_value=1,
                    max_value=200,
                    value=10
                )

                instructions = st.text_area(
                    "Doctor's Instructions",
                    placeholder="Enter exercise instructions..."
                )

                prescribe = st.form_submit_button("Save Prescription")

                if prescribe:

                    save_prescription(
                        patient["id"],
                        exercise,
                        int(target),
                        instructions
                    )

                    st.success(
                        f"Prescription saved for {patient['name']}!"
                    )

                    st.rerun()


    elif doctor_section == "Current Prescription":

        st.markdown("### 📋 Current Prescription")

        patient = patient_selector("Choose Patient for Current Prescription")

        if patient:

            prescription = get_active_prescription(patient["id"])

            if prescription:

                st.write(f"**Patient:** {patient['name']}")

                st.write(
                    f"**Exercise:** {prescription['exercise']}"
                )

                st.write(
                    f"**Target:** {prescription['target_reps']} repetitions"
                )

                st.write(
                    f"**Instructions:** "
                    f"{prescription['instructions'] or 'No additional instructions'}"
                )

                st.caption(
                    f"Prescribed on: {prescription['prescribed_date']}"
                )

            else:
                st.info("No active prescription for this patient.")


    elif doctor_section == "All Patient Prescriptions":

        st.markdown("### 📚 All Patient Prescriptions")

        prescriptions = get_all_prescriptions()

        if prescriptions:

            st.dataframe(
                pd.DataFrame(prescriptions)[
                    [
                        "patient_name",
                        "exercise",
                        "target_reps",
                        "instructions",
                        "prescribed_date",
                        "active"
                    ]
                ].rename(
                    columns={
                        "patient_name": "Patient",
                        "exercise": "Exercise",
                        "target_reps": "Target Reps",
                        "instructions": "Instructions",
                        "prescribed_date": "Prescribed Date",
                        "active": "Active"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No prescriptions created yet.")


    elif doctor_section == "Session History":

        st.markdown("### 📊 Patient Session History")

        show_history()


# --------------------------------------------------
# PATIENT PAGE
# --------------------------------------------------

elif page == "Patient's Page":

    page_title(
        "🧑 Patient Dashboard",
        "View your exercise programme and personal exercise history."
    )

    patient = patient_selector("Select Your Name")

    if patient:

        st.markdown("---")

        st.markdown(
            f"### Welcome, {patient['name']}! 👋"
        )

        patient_section = st.radio(
            "Patient Dashboard",
            [
                "Current Prescription",
                "My Session History"
            ],
            horizontal=True,
            key="patient_dashboard_section"
        )

        if patient_section == "Current Prescription":

            prescription = get_active_prescription(patient["id"])

            if prescription:

                st.markdown("### 📝 Your Exercise Prescription")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Assigned Exercise",
                    prescription["exercise"]
                )

                col2.metric(
                    "Doctor's Target",
                    f"{prescription['target_reps']} reps"
                )

                st.info(
                    prescription["instructions"]
                    or "Follow the exercise instructions and work within your comfort."
                )

                st.caption(
                    f"Prescribed on: {prescription['prescribed_date']}"
                )

                st.success(
                    "Your repetition target is set by your doctor and cannot be edited here."
                )

                if st.button("Go to Exercise Coach"):

                    st.session_state.selected_patient_id = patient["id"]

                    st.session_state.selected_prescription_id = prescription["id"]

                    st.session_state.selected_exercise = prescription["exercise"]

                    st.info(
                        "Choose Exercise Coach from the sidebar to start."
                    )

            else:

                st.warning(
                    "No active exercise prescription is available. "
                    "Please contact your doctor."
                )

        else:

            st.markdown("### 📈 Your Session History")

            show_history(patient["id"])


# --------------------------------------------------
# EXERCISE COACH PAGE
# --------------------------------------------------

elif page == "Exercise Coach":

    page_title(
        "🏃 Exercise Coach",
        "Perform your prescribed exercise with real-time pose monitoring and voice guidance."
    )

    patient = patient_selector("Choose Patient for Exercise")

    if patient:

        prescription = get_active_prescription(patient["id"])

        if not prescription:

            st.warning(
                "No active prescription found. "
                "Please ask the doctor to prescribe an exercise first."
            )

        else:

            exercise = prescription["exercise"]

            target = prescription["target_reps"]

            st.markdown("### 📋 Doctor's Exercise Plan")

            col1, col2, col3 = st.columns(3)

            col1.metric("Patient", patient["name"])

            col2.metric("Exercise", exercise)

            col3.metric("Target Repetitions", target)

            st.info(
                prescription["instructions"]
                or "Perform the exercise slowly and comfortably."
            )

            st.markdown("---")

            st.markdown("### ⚠️ Important Safety Reminder")

            safety_message = (
                "Stop exercising if you experience pain, "
                "dizziness or discomfort. Follow your doctor's instructions."
            )

            st.warning(safety_message)

            st.markdown("---")

            st.markdown("### 📷 Live Exercise Camera")

            st.write(
                "Allow camera permission when your browser requests it. "
                "Keep your full body visible in the camera."
            )

            ctx = webrtc_streamer(
                key=f"exercise_{patient['id']}_{prescription['id']}",

                mode=WebRtcMode.SENDRECV,

                video_processor_factory=lambda: ExerciseVideoProcessor(
                    exercise
                ),

                media_stream_constraints={
                    "video": True,
                    "audio": False
                },

                rtc_configuration={
                    "iceServers": [
                        {
                            "urls": [
                                "stun:stun.l.google.com:19302"
                            ]
                        }
                    ]
                },

                async_processing=True
            )

            st.markdown("---")

            st.markdown("### 📊 Exercise Progress")

            if ctx.video_processor:

                processor = ctx.video_processor

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Completed Repetitions",
                    processor.reps
                )

                col2.metric(
                    "Target Repetitions",
                    target
                )

                col3.metric(
                    "Current Angle",
                    f"{processor.knee_angle:.1f}°"
                )

                progress = min(
                    processor.reps / target,
                    1.0
                )

                st.progress(progress)

                st.markdown("### 💬 Live Exercise Feedback")

                st.info(processor.feedback)

                # Voice guidance controls

                st.markdown("### 🔊 Audio Guidance")

                voice_enabled = st.checkbox(
                    "Enable automatic voice guidance",
                    value=True,
                    key=f"voice_{patient['id']}_{prescription['id']}"
                )

                # Track the last spoken feedback version

                voice_key = (
                    f"{patient['id']}_{prescription['id']}"
                )

                last_version = st.session_state.last_spoken_versions.get(
                    voice_key,
                    -1
                )

                current_version = processor.feedback_version

                auto_speak = (
                    voice_enabled
                    and current_version != last_version
                )

                include_safety = (
                    auto_speak and last_version == -1
                )

                speak_now = st.button(
                    "🔊 Speak Current Feedback",
                    key=f"speak_{voice_key}"
                )

                show_voice_guidance(
                    feedback=processor.feedback,
                    safety_message=safety_message,
                    auto_speak=auto_speak,
                    speak_now=speak_now,
                    include_safety=include_safety
                )

                if auto_speak:

                    st.session_state.last_spoken_versions[
                        voice_key
                    ] = current_version

                if not voice_enabled:

                    st.caption(
                        "Automatic voice announcements are disabled. "
                        "You can still use the Speak Current Feedback button."
                    )

                if processor.reps >= target:

                    st.success(
                        "🎉 Congratulations! You have reached the prescribed target."
                    )

                st.caption(
                    "Use Refresh Metrics to update the dashboard and "
                    "check for new feedback. The video itself displays live values."
                )

                if st.button("Refresh Metrics"):

                    st.rerun()

                if st.button("Save Exercise Session"):

                    save_key = (
                        patient["id"],
                        prescription["id"],
                        processor.reps,
                        processor.start_time
                    )

                    if save_key in st.session_state.saved_session_keys:

                        st.warning(
                            "This session has already been saved."
                        )

                    elif processor.reps == 0:

                        st.warning(
                            "Complete at least one repetition before saving."
                        )

                    else:

                        duration = int(
                            time.monotonic() - processor.start_time
                        )

                        save_session(
                            patient["id"],
                            prescription["id"],
                            exercise,
                            processor.reps,
                            target,
                            duration
                        )

                        st.session_state.saved_session_keys.add(
                            save_key
                        )

                        st.success(
                            "Exercise session saved successfully!"
                        )

            else:

                st.info(
                    "Start the camera to begin your exercise session."
                )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    page_title(
        "ℹ️ About the Project",
        "Home Physiotherapy & Exercise Form Coach"
    )

    st.markdown("### 🎯 Project Objective")

    st.write("""
    This project demonstrates a doctor-guided home exercise
    monitoring platform using computer vision.

    Doctors can prescribe exercises and repetition targets.
    Patients can view their assigned programmes and perform
    exercises while the system monitors body landmarks,
    calculates joint angles and counts repetitions.

    The application also provides on-screen exercise feedback
    and browser-based text-to-speech guidance.
    """)

    st.markdown("### 🛠️ Technologies Used")

    technologies = [
        "Python 3.11",
        "Streamlit",
        "MediaPipe Tasks API",
        "OpenCV",
        "Streamlit WebRTC",
        "SQLite",
        "Pandas",
        "Browser Speech Synthesis"
    ]

    for technology in technologies:
        st.write(f"🔹 {technology}")

    st.markdown("### 🏋️ Supported Exercises")

    st.write("""
    - Squats
    - Shoulder Raises
    - Seated Knee Extensions
    """)

    st.markdown("### 🔊 Voice Guidance")

    st.write("""
    The application uses the browser's built-in speech synthesis
    feature to read exercise feedback aloud. Voice availability
    depends on the browser and device.
    """)

    st.markdown("### ⚠️ Medical Disclaimer")

    st.warning("""
    This application is an educational project that provides
    basic exercise monitoring and form feedback.

    It does not provide medical diagnosis or replace professional
    physiotherapy assessment. Exercise selection, suitable movement
    ranges and repetition targets must be determined by a qualified
    healthcare professional.

    Stop exercising if you experience pain, dizziness or discomfort.
    """)
