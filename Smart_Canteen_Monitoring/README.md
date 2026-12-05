# Smart Canteen Monitoring

## Run on Windows (recommended: Python 3.11)

1. Extract this ZIP.
2. Open the extracted `Smart_Canteen_Monitoring` folder in VS Code.
3. Open Terminal and run:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the MediaPipe EfficientDet-Lite0 model automatically.

## Recorded CCTV
Open the **CCTV video** tab, upload MP4/AVI/MOV, adjust the orange queue rectangle in the sidebar, then click **Process CCTV video**.

## Mobile IP Webcam (Android)
1. Install and open **IP Webcam** on the Android phone.
2. Connect phone and computer to the same Wi-Fi.
3. In IP Webcam, tap **Start server**.
4. Note the IP address shown by the phone.
5. In Streamlit, open **Mobile IP Webcam** and enter `http://PHONE-IP:8080/video`.
6. Click **Start live capture**.

If the stream does not connect, confirm Windows firewall allows Python/OpenCV and both devices are on the same Wi-Fi. Some IP Webcam versions expose the stream at `/video`; check the URL shown in the app.

## Roboflow dataset
Your Roboflow YOLOv8 export is included in `roboflow_dataset/`. It contains 12 annotated images and labels for one class (`Person`). It is included as the project's custom dataset and future training asset. It is not a trained model and is not directly loaded by MediaPipe.

## Metrics
- People detected: count of person detections in each sampled frame.
- Unique tracked IDs: approximate count from centroid matching.
- Queue length: number of detected people whose center falls inside the orange queue rectangle.
- Queue dwell: accumulated sampled time each tracked ID remains inside the queue rectangle.

This is a prototype for demonstration, not a validated production people-counting system. Tracking IDs may change during occlusion, and queue accuracy depends on camera angle and ROI placement.
