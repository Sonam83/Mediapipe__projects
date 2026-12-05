import os
import time
import urllib.request
from collections import defaultdict

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Canteen Monitor", page_icon="🍽️", layout="wide")

MODEL_PATH = os.path.join("models", "efficientdet_lite0.tflite")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs("models", exist_ok=True)
        with st.spinner("Downloading MediaPipe person-detection model..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


@st.cache_resource
def load_detector(model_path):
    BaseOptions = mp.tasks.BaseOptions
    ObjectDetector = mp.tasks.vision.ObjectDetector
    ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
    options = ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        score_threshold=0.45,
        max_results=30,
        category_allowlist=["person"],
    )
    return ObjectDetector.create_from_options(options)


class CentroidTracker:
    """Small centroid tracker for a simple demo; IDs can change after occlusion."""
    def __init__(self, max_distance=90, max_missing=12):
        self.next_id = 1
        self.objects = {}
        self.missing = {}
        self.max_distance = max_distance
        self.max_missing = max_missing

    def update(self, centers):
        assigned = {}
        used = set()
        # Match current detections to closest existing centroids.
        for idx, center in enumerate(centers):
            best_id, best_dist = None, self.max_distance
            for object_id, old_center in self.objects.items():
                if object_id in used:
                    continue
                dist = float(np.linalg.norm(np.array(center) - np.array(old_center)))
                if dist < best_dist:
                    best_id, best_dist = object_id, dist
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
            assigned[idx] = best_id
            used.add(best_id)
            self.objects[best_id] = center
            self.missing[best_id] = 0

        for object_id in list(self.objects):
            if object_id not in used:
                self.missing[object_id] = self.missing.get(object_id, 0) + 1
                if self.missing[object_id] > self.max_missing:
                    self.objects.pop(object_id, None)
                    self.missing.pop(object_id, None)
        return assigned


def detect_people(detector, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)
    boxes, centers = [], []
    h, w = frame.shape[:2]
    for detection in result.detections:
        category = detection.categories[0]
        if category.category_name.lower() != "person":
            continue
        box = detection.bounding_box
        x1 = max(0, box.origin_x)
        y1 = max(0, box.origin_y)
        x2 = min(w, x1 + box.width)
        y2 = min(h, y1 + box.height)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((x1, y1, x2, y2, float(category.score)))
        centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
    return boxes, centers


def process_video(video_path, sample_every, roi, progress, status):
    detector = load_detector(ensure_model())
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tracker = CentroidTracker()
    seen_ids = set()
    queue_frames = defaultdict(int)
    rows = []
    frame_index = 0
    last_preview = None
    roi_x1, roi_y1, roi_x2, roi_y2 = roi

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        if (frame_index - 1) % sample_every != 0:
            continue

        timestamp_ms = int((frame_index / fps) * 1000)
        boxes, centers = detect_people(detector, frame, timestamp_ms)
        ids = tracker.update(centers)
        h, w = frame.shape[:2]
        qx1, qy1 = int(roi_x1 * w), int(roi_y1 * h)
        qx2, qy2 = int(roi_x2 * w), int(roi_y2 * h)
        queue_count = 0

        for i, (x1, y1, x2, y2, score) in enumerate(boxes):
            person_id = ids[i]
            seen_ids.add(person_id)
            cx, cy = centers[i]
            in_queue = qx1 <= cx <= qx2 and qy1 <= cy <= qy2
            if in_queue:
                queue_count += 1
                queue_frames[person_id] += sample_every / fps
            color = (30, 210, 190) if in_queue else (80, 180, 90)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Person {person_id} {score:.2f}", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        cv2.rectangle(frame, (qx1, qy1), (qx2, qy2), (0, 165, 255), 2)
        cv2.putText(frame, "QUEUE AREA", (qx1, max(25, qy1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        rows.append({
            "Frame": frame_index,
            "Time_Seconds": round(frame_index / fps, 2),
            "People_Detected": len(boxes),
            "Queue_Length": queue_count,
            "Unique_Tracked_IDs_So_Far": len(seen_ids),
        })
        last_preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if total_frames:
            progress.progress(min(frame_index / total_frames, 1.0))
        status.write(f"Processing frame {frame_index}" + (f" / {total_frames}" if total_frames else ""))

    cap.release()
    if not rows:
        raise RuntimeError("No frames were processed.")
    analytics = pd.DataFrame(rows)
    dwell = pd.DataFrame([
        {"Person_ID": pid, "Queue_Dwell_Seconds": round(seconds, 2)}
        for pid, seconds in queue_frames.items()
    ])
    analytics.to_csv(os.path.join(OUTPUT_DIR, "frame_analytics.csv"), index=False)
    dwell.to_csv(os.path.join(OUTPUT_DIR, "queue_dwell.csv"), index=False)
    summary = pd.DataFrame([
        {"Metric": "Unique tracked IDs (estimate)", "Value": len(seen_ids)},
        {"Metric": "Maximum queue length", "Value": int(analytics["Queue_Length"].max())},
        {"Metric": "Average queue length", "Value": round(float(analytics["Queue_Length"].mean()), 2)},
        {"Metric": "Average queue-zone dwell (seconds)", "Value": round(float(dwell["Queue_Dwell_Seconds"].mean()), 2) if not dwell.empty else 0},
        {"Metric": "Frames sampled", "Value": len(analytics)},
    ])
    summary.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)
    return analytics, dwell, summary, last_preview


def show_results(analytics, dwell, summary, preview):
    st.subheader("Processed video")
    if preview is not None:
        st.image(preview, use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Unique tracked IDs*", int(analytics["Unique_Tracked_IDs_So_Far"].max()))
    m2.metric("Peak queue", int(analytics["Queue_Length"].max()))
    m3.metric("Average queue", round(float(analytics["Queue_Length"].mean()), 2))
    st.line_chart(analytics.set_index("Time_Seconds")[["Queue_Length", "People_Detected"]])
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download frame analytics CSV", analytics.to_csv(index=False), "frame_analytics.csv", "text/csv")
    st.download_button("Download queue dwell CSV", dwell.to_csv(index=False), "queue_dwell.csv", "text/csv")
    st.download_button("Download summary CSV", summary.to_csv(index=False), "summary.csv", "text/csv")
    st.caption("*Tracked IDs are estimates from simple centroid matching; IDs can change when people overlap or leave the frame.")


st.title("🍽️ Smart Canteen Monitoring")
st.caption("Person detection • Footfall estimate • Queue monitoring")

with st.sidebar:
    st.header("Queue area")
    st.caption("Adjust the orange rectangle to cover the queue area in your CCTV view.")
    x1 = st.slider("Left", 0, 90, 45, 1) / 100
    y1 = st.slider("Top", 0, 90, 35, 1) / 100
    x2 = st.slider("Right", 10, 100, 95, 1) / 100
    y2 = st.slider("Bottom", 10, 100, 95, 1) / 100
    sample_every = st.select_slider("Process every Nth frame", options=[1, 2, 3, 5, 8, 10], value=3)
    st.caption("Higher frame skipping is faster; lower is more detailed.")

tab_video, tab_live, tab_about = st.tabs(["📁 CCTV video", "📱 Mobile IP Webcam", "ℹ️ Project"])

with tab_video:
    st.subheader("Upload recorded CCTV footage")
    uploaded = st.file_uploader("Choose an MP4, AVI or MOV file", type=["mp4", "avi", "mov"])
    if uploaded:
        st.video(uploaded)
        if st.button("Process CCTV video", type="primary"):
            temp_path = os.path.join(OUTPUT_DIR, uploaded.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded.getbuffer())
            p = st.progress(0)
            s = st.empty()
            try:
                analytics, dwell, summary, preview = process_video(
                    temp_path, sample_every, (x1, y1, x2, y2), p, s
                )
                st.session_state["last_results"] = (analytics, dwell, summary, preview)
                s.success("Video processing completed.")
            except Exception as exc:
                st.error(f"Processing failed: {exc}")
    if "last_results" in st.session_state:
        show_results(*st.session_state["last_results"])

with tab_live:
    st.subheader("Connect Android phone using IP Webcam")
    st.write("Install **IP Webcam** on your Android phone, connect phone and computer to the same Wi-Fi, start the server, then enter the stream URL.")
    st.markdown("Typical URL: `http://PHONE-IP:8080/video`")
    stream_url = st.text_input("IP Webcam stream URL", placeholder="http://192.168.1.10:8080/video")
    live_seconds = st.number_input("Capture duration (seconds)", min_value=5, max_value=60, value=15, step=5)
    if st.button("Start live capture", type="primary"):
        if not stream_url.strip():
            st.warning("Enter your phone's IP Webcam video URL.")
        else:
            cap = cv2.VideoCapture(stream_url.strip())
            if not cap.isOpened():
                st.error("Could not connect. Check the phone IP, /video URL, Wi-Fi and IP Webcam server.")
            else:
                detector = load_detector(ensure_model())
                tracker = CentroidTracker()
                seen = set()
                queue_counts = []
                preview_box = st.empty()
                status = st.empty()
                start = time.time()
                frame_no = 0
                while time.time() - start < live_seconds:
                    ok, frame = cap.read()
                    if not ok:
                        status.warning("Stream stopped or frame unavailable.")
                        break
                    frame_no += 1
                    if frame_no % sample_every:
                        continue
                    boxes, centers = detect_people(detector, frame, int((time.time() - start) * 1000))
                    ids = tracker.update(centers)
                    h, w = frame.shape[:2]
                    qx1, qy1, qx2, qy2 = int(x1*w), int(y1*h), int(x2*w), int(y2*h)
                    qcount = 0
                    for i, (bx1, by1, bx2, by2, score) in enumerate(boxes):
                        pid = ids[i]
                        seen.add(pid)
                        cx, cy = centers[i]
                        in_queue = qx1 <= cx <= qx2 and qy1 <= cy <= qy2
                        qcount += int(in_queue)
                        color = (30, 210, 190) if in_queue else (80, 180, 90)
                        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
                        cv2.putText(frame, f"Person {pid}", (bx1, max(20, by1-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    cv2.rectangle(frame, (qx1,qy1), (qx2,qy2), (0,165,255), 2)
                    queue_counts.append(qcount)
                    preview_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                    status.write(f"Live capture • Visitors (tracked IDs): {len(seen)} • Queue now: {qcount}")
                cap.release()
                st.success(f"Capture ended. Estimated unique tracked IDs: {len(seen)} | Peak queue: {max(queue_counts) if queue_counts else 0}")
                st.caption("Live capture is a short demonstration session; it does not save continuous CCTV footage.")

with tab_about:
    st.markdown("""
    **Detection:** MediaPipe Tasks Object Detector (EfficientDet-Lite0, pretrained COCO model).

    **Roboflow:** The project includes your exported Roboflow YOLOv8 dataset (12 annotated frames). It is retained as the custom canteen dataset; it is not used as MediaPipe model weights.

    **Analytics:** People detected per sampled frame, approximate unique tracked IDs, queue occupancy and queue-zone dwell estimate.

    **Limitations:** This is a demonstration prototype. Centroid tracking can switch IDs when people overlap. Queue metrics depend on the selected rectangle. It does not identify customers or detect food purchases.
    """)
