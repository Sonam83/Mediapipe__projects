import json
import tempfile
import time
from io import BytesIO
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import tensorflow as tf

from gtts import gTTS


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SignBridge AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "signbridge_cnn.keras"
LABEL_PATH = BASE_DIR / "models" / "label_mapping.json"
TASK_PATH = BASE_DIR / "models" / "hand_landmarker.task"

FEATURES = 126
CONFIDENCE_THRESHOLD = 0.40


# ============================================================
# 2. CUSTOM UI
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: #f1f5f9;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    text-align: center;
    padding: 25px 10px;
}

.hero h1 {
    font-size: 44px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.hero p {
    color: #94a3b8;
    font-size: 17px;
}

.info-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px;
    margin: 10px 0 20px 0;
}

.result-card {
    background: #123b36;
    border: 1px solid #267568;
    border-radius: 14px;
    padding: 22px;
    text-align: center;
    margin: 15px 0;
}

.result-card h2 {
    color: #6ee7b7;
    font-size: 30px;
}

.small-note {
    color: #94a3b8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🤟 SignBridge AI</h1>
    <p>YOUR HANDS, YOUR VOICE</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <b>Welcome to SignBridge AI</b><br><br>
    Convert Indian Sign Language adjective signs into
    recognizable text and speech using computer vision
    and deep learning.
    <br><br>
    <span class="small-note">
    Prototype supporting nine isolated adjective signs.
    It is not a complete sentence translator.
    </span>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD MODEL AND LABELS
# ============================================================

@st.cache_resource
def load_resources():

    for path in [MODEL_PATH, LABEL_PATH, TASK_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    if all(str(k).isdigit() for k in mapping):
        labels = {
            int(k): str(v)
            for k, v in mapping.items()
        }
    else:
        labels = {
            int(v): str(k)
            for k, v in mapping.items()
        }

    # Read expected dimensions directly from trained model.

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        raise ValueError("This app expects a single-input model.")

    num_frames = int(input_shape[1])
    num_features = int(input_shape[2])

    if num_features != FEATURES:
        raise ValueError(
            f"Model expects {num_features} features, "
            f"but app is configured for {FEATURES}."
        )

    if model.output_shape[-1] != len(labels):
        raise ValueError(
            "Model output count does not match label mapping."
        )

    if sorted(labels.keys()) != list(range(len(labels))):
        raise ValueError(
            "Label indexes must start at zero and be consecutive."
        )

    return model, labels, num_frames


# ============================================================
# 5. LOAD MEDIAPIPE
# ============================================================

@st.cache_resource
def load_detector():

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(TASK_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2
    )

    return mp.tasks.vision.HandLandmarker.create_from_options(
        options
    )


try:
    model, labels, NUM_FRAMES = load_resources()
    detector = load_detector()

except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


# ============================================================
# 6. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Hand Recognition")

    hand_mode = st.radio(
        "Choose recognition mode",
        [
            "Auto (1 or 2 hands)",
            "One hand",
            "Two hands"
        ]
    )

    if hand_mode == "Auto (1 or 2 hands)":
        hand_mode = "Auto"

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** CNN")
    st.write(f"**Frames:** {NUM_FRAMES}")
    st.write(f"**Features:** {FEATURES}")
    st.write(f"**Classes:** {len(labels)}")

    st.divider()

    st.caption("SignBridge AI | Prototype")


# ============================================================
# 7. FEATURE EXTRACTION
# ============================================================

def extract_features(frame, detector, hand_mode):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(mp_image)

    hands = result.hand_landmarks or []

    detected_count = len(hands)

    if hand_mode == "One hand":
        hands = hands[:1]

    elif hand_mode == "Two hands":
        hands = hands[:2]

    features = []

    for hand in hands:

        for landmark in hand:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    features = features[:FEATURES]

    if len(features) < FEATURES:

        features.extend(
            [0.0] * (FEATURES - len(features))
        )

    return (
        np.asarray(features, dtype=np.float32),
        detected_count
    )


# ============================================================
# 8. VIDEO FEATURE EXTRACTION
# ============================================================

def process_video(video_path, hand_mode):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open the video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise ValueError("No readable frames found in video.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES
    ).astype(int)

    sequence = []
    hand_counts = []

    try:

        for index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = cap.read()

            if not success:

                sequence.append(
                    np.zeros(FEATURES, dtype=np.float32)
                )

                hand_counts.append(0)
                continue

            features, count = extract_features(
                frame,
                detector,
                hand_mode
            )

            sequence.append(features)
            hand_counts.append(count)

    finally:
        cap.release()

    return (
        np.asarray(sequence, dtype=np.float32),
        hand_counts
    )


# ============================================================
# 9. PREDICTION
# ============================================================

def predict_sign(sequence):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    ).reshape(
        1,
        NUM_FRAMES,
        FEATURES
    )

    probabilities = model.predict(
        sequence,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_label = labels[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    return predicted_label, confidence, probabilities


# ============================================================
# 10. AUTOMATIC SPEECH GENERATION
# ============================================================

def generate_speech(label):

    """
    Convert the predicted sign label into English audio.
    """

    audio_buffer = BytesIO()

    spoken_text = (
        str(label)
        .replace("_", " ")
        .replace("-", " ")
    )

    speech = gTTS(
        text=spoken_text,
        lang="en"
    )

    speech.write_to_fp(audio_buffer)

    return audio_buffer.getvalue()


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

def display_result(
    label,
    confidence,
    probabilities,
    hand_count,
    audio_bytes=None,
    audio_error=None,
    audio_key="result"
):

    st.markdown("---")

    st.subheader("🎯 Recognition Result")

    st.markdown(
        f"""
        <div class="result-card">
            <h2>{label.replace('_', ' ').title()}</h2>
            <h3>{confidence * 100:.2f}% confidence</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Hands detected",
        hand_count
    )

    col2.metric(
        "Prediction confidence",
        f"{confidence * 100:.2f}%"
    )

    if confidence < CONFIDENCE_THRESHOLD:

        st.warning(
            "Low confidence. Please perform the sign clearly "
            "and try again."
        )

    st.subheader("📊 Class Probabilities")

    for index, probability in enumerate(probabilities):

        label_name = labels[index]

        st.write(
            f"**{label_name}** — {probability * 100:.2f}%"
        )

        st.progress(float(probability))

    # --------------------------------------------------------
    # AUTOMATIC AUDIO OUTPUT
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("🔊 Spoken Output")

    if audio_bytes:

        pending_key = f"{audio_key}_audio_pending"

        # Replay button

        if st.button(
            "↻ Replay audio",
            key=f"{audio_key}_replay"
        ):

            st.session_state[pending_key] = True

        autoplay_now = st.session_state.get(
            pending_key,
            True
        )

        st.audio(
            audio_bytes,
            format="audio/mp3",
            autoplay=autoplay_now
        )

        # Prevent audio from restarting on unrelated reruns.

        st.session_state[pending_key] = False

    elif audio_error:

        st.warning(
            "The sign was predicted, but speech could not be generated. "
            f"Check your internet connection and try again. "
            f"Details: {audio_error}"
        )

    else:

        st.info("Audio will appear here after a prediction.")


# ============================================================
# 12. MAIN INPUT TABS
# ============================================================

upload_tab, webcam_tab = st.tabs([
    "📁 Upload Video",
    "📷 Live Webcam"
])


# ============================================================
# 13. VIDEO UPLOAD
# ============================================================

with upload_tab:

    st.subheader("📁 Upload your sign video")

    st.write(
        "Upload a video containing one adjective sign."
    )

    uploaded_file = st.file_uploader(
        "Choose video file",
        type=["mp4", "mov", "avi"],
        key="video_upload"
    )

    if uploaded_file is not None:

        st.video(uploaded_file)

        if st.button(
            "🚀 Recognize Sign",
            type="primary",
            use_container_width=True,
            key="upload_predict"
        ):

            temp_path = None

            try:

                with st.spinner(
                    "Analyzing hand movements..."
                ):

                    suffix = (
                        Path(uploaded_file.name).suffix
                        or ".mp4"
                    )

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = temp_file.name

                    sequence, hand_counts = process_video(
                        temp_path,
                        hand_mode
                    )

                    label, confidence, probabilities = predict_sign(
                        sequence
                    )

                    # Generate audio automatically.

                    audio_bytes = None
                    audio_error = None

                    try:

                        audio_bytes = generate_speech(label)

                    except Exception as speech_error:

                        audio_error = str(speech_error)

                    st.session_state.upload_result = {
                        "label": label,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "hands": max(hand_counts, default=0),
                        "audio": audio_bytes,
                        "audio_error": audio_error
                    }

                    st.session_state.upload_audio_pending = True

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                if (
                    temp_path
                    and Path(temp_path).exists()
                ):

                    Path(temp_path).unlink()

    # Display prediction and automatic audio.

    if "upload_result" in st.session_state:

        result = st.session_state.upload_result

        display_result(
            result["label"],
            result["confidence"],
            result["probabilities"],
            result["hands"],
            result.get("audio"),
            result.get("audio_error"),
            audio_key="upload"
        )


# ============================================================
# 14. LIVE WEBCAM
# ============================================================

with webcam_tab:

    st.subheader("📷 Live Sign Recognition")

    st.write(
        "Position your hands in front of the camera "
        "and click Start Recognition."
    )

    st.markdown("""
    <div class="info-card">
        <b>Instructions</b><br>
        1. Allow webcam access if requested.<br>
        2. Keep your hands visible.<br>
        3. Perform one sign at a time.<br>
        4. Wait until frame collection finishes.
    </div>
    """, unsafe_allow_html=True)

    camera_col, preview_col = st.columns([1, 1])

    with camera_col:

        st.info(
            f"The system will collect {NUM_FRAMES} frames."
        )

        start_camera = st.button(
            "▶️ Start Sign Recognition",
            type="primary",
            use_container_width=True,
            key="start_webcam"
        )

    with preview_col:

        st.caption(
            "Your webcam preview will appear here."
        )

    if start_camera:

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            st.error(
                "Unable to access webcam. "
                "Close other camera applications and try again."
            )

        else:

            cap.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            preview = st.empty()
            progress = st.progress(0)
            status = st.empty()

            sequence = []
            hand_counts = []

            try:

                status.info(
                    "Camera opened. Get ready..."
                )

                time.sleep(2)

                for i in range(NUM_FRAMES):

                    success, frame = cap.read()

                    if not success:
                        break

                    features, hand_count = extract_features(
                        frame,
                        detector,
                        hand_mode
                    )

                    sequence.append(features)
                    hand_counts.append(hand_count)

                    # Mirror only the preview.
                    # Do not change the inference frame.

                    display_frame = cv2.cvtColor(
                        cv2.flip(frame, 1),
                        cv2.COLOR_BGR2RGB
                    )

                    preview.image(
                        display_frame,
                        channels="RGB",
                        use_container_width=True
                    )

                    progress.progress(
                        (i + 1) / NUM_FRAMES
                    )

                    status.info(
                        f"Collecting frames: {i + 1}/{NUM_FRAMES}"
                    )

                cap.release()

                if len(sequence) != NUM_FRAMES:

                    st.error(
                        f"Only {len(sequence)} frames collected. "
                        "Please try again."
                    )

                else:

                    status.success(
                        "Frame collection completed. Predicting..."
                    )

                    sequence = np.asarray(
                        sequence,
                        dtype=np.float32
                    )

                    label, confidence, probabilities = predict_sign(
                        sequence
                    )

                    # Generate audio automatically.

                    audio_bytes = None
                    audio_error = None

                    try:

                        audio_bytes = generate_speech(label)

                    except Exception as speech_error:

                        audio_error = str(speech_error)

                    st.session_state.webcam_result = {
                        "label": label,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "hands": max(hand_counts, default=0),
                        "audio": audio_bytes,
                        "audio_error": audio_error
                    }

                    st.session_state.webcam_audio_pending = True

                    status.success(
                        "Recognition completed!"
                    )

            except Exception as error:

                st.error(
                    f"Webcam processing failed: {error}"
                )

            finally:

                cap.release()

    # Display prediction and automatic audio.

    if "webcam_result" in st.session_state:

        result = st.session_state.webcam_result

        display_result(
            result["label"],
            result["confidence"],
            result["probabilities"],
            result["hands"],
            result.get("audio"),
            result.get("audio_error"),
            audio_key="webcam"
        )


# ============================================================
# 15. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">
        🤟 <b>SignBridge AI</b><br>
        Your Hands, Your Voice<br>
        <span class="small-note">
        Indian Sign Language Recognition Prototype
        </span>
    </div>
    """,
    unsafe_allow_html=True
)