
import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------
# 1. Load Face Landmarker
# --------------------------------

MODEL_PATH = "face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

detector = vision.FaceLandmarker.create_from_options(options)


# --------------------------------
# 2. Start Webcam
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found!")
    detector.close()
    exit()

timestamp = 0


# --------------------------------
# 3. Helper Function
# --------------------------------

def distance(point1, point2, width, height):

    x1, y1 = int(point1.x * width), int(point1.y * height)
    x2, y2 = int(point2.x * width), int(point2.y * height)

    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


# --------------------------------
# 4. Main Loop
# --------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    feedback = "Looking for your face..."
    all_ready = False

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        # --------------------------------
        # 5. Face Position
        # --------------------------------

        nose = landmarks[1]

        nose_x = int(nose.x * width)
        nose_y = int(nose.y * height)

        cv2.circle(
            frame,
            (nose_x, nose_y),
            5,
            (0, 255, 0),
            -1
        )

        centered = 0.35 < nose.x < 0.65

        # --------------------------------
        # 6. Head Alignment
        # --------------------------------

        left_eye = landmarks[33]
        right_eye = landmarks[263]

        eye_difference = abs(
            left_eye.y - right_eye.y
        )

        straight = eye_difference < 0.035

        # Draw eye points
        for point in [left_eye, right_eye]:

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                frame,
                (x, y),
                5,
                (255, 0, 0),
                -1
            )

        # --------------------------------
        # 7. Simple Smile Estimation
        # --------------------------------

        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        upper_lip = landmarks[13]

        corner_average = (
            left_mouth.y + right_mouth.y
        ) / 2

        smiling = corner_average < upper_lip.y - 0.005

        # Draw mouth points
        for point in [left_mouth, right_mouth, upper_lip]:

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 255),
                -1
            )

        # --------------------------------
        # 8. Generate Feedback
        # --------------------------------

        if not centered:
            feedback = "Come back to the spotlight!"

        elif not straight:
            feedback = "Straighten up, superstar!"

        elif not smiling:
            feedback = "Your smile is on leave!"

        else:
            feedback = "CEO profile picture approved!"
            all_ready = True

        # --------------------------------
        # 9. Display Status
        # --------------------------------

        cv2.putText(
            frame,
            f"Face Centered: {'YES' if centered else 'NO'}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if centered else (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Head Straight: {'YES' if straight else 'NO'}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if straight else (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Smile: {'YES' if smiling else 'NO'}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if smiling else (0, 0, 255),
            2
        )

    # --------------------------------
    # 10. Show AI Feedback
    # --------------------------------

    cv2.rectangle(
        frame,
        (0, height - 65),
        (width, height),
        (40, 40, 40),
        -1
    )

    cv2.putText(
        frame,
        feedback,
        (20, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    if all_ready:
        cv2.putText(
            frame,
            "Press S to capture selfie",
            (width - 300, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("AI Selfie Coach", frame)

    # --------------------------------
    # 11. Keyboard Controls
    # --------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and all_ready:

        filename = f"selfie_{int(time.time())}.jpg"

        cv2.imwrite(filename, frame)

        print("Selfie captured:", filename)

    elif key == 27:
        break

    timestamp += 33


# --------------------------------
# 12. Release Resources
# --------------------------------

cap.release()
detector.close()
cv2.destroyAllWindows()
