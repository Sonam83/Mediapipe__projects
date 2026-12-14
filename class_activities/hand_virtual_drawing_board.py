
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Load model
MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

# 2. Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not found!")
    detector.close()
    exit()

canvas = None
previous_point = None
smooth_x, smooth_y = None, None
timestamp = 0

while True:

    success, frame = cap.read()

    if not success:
        print("Cannot read camera frame")
        break

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    if canvas is None:
        canvas = np.ones(
            (height, width, 3),
            dtype=np.uint8
        ) * 255

    # 3. Hand detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    drawing = False

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        # Thumb tip and index tip
        thumb = hand[4]
        index = hand[8]

        x = int(index.x * width)
        y = int(index.y * height)

        # Smooth movement
        if smooth_x is None:
            smooth_x, smooth_y = x, y
        else:
            smooth_x = int(0.4 * x + 0.6 * smooth_x)
            smooth_y = int(0.4 * y + 0.6 * smooth_y)

        # Distance between thumb and index
        distance = np.sqrt(
            (thumb.x - index.x) ** 2 +
            (thumb.y - index.y) ** 2
        )

        # Pinch threshold
        if distance < 0.06:

            drawing = True

            current_point = (smooth_x, smooth_y)

            if previous_point is not None:
                cv2.line(
                    canvas,
                    previous_point,
                    current_point,
                    (0, 0, 0),
                    4
                )

            previous_point = current_point

            cv2.circle(
                frame,
                current_point,
                7,
                (0, 255, 0),
                -1
            )

        else:
            previous_point = None

            cv2.circle(
                frame,
                (smooth_x, smooth_y),
                7,
                (0, 0, 255),
                -1
            )

        cv2.circle(
            frame,
            (int(thumb.x * width), int(thumb.y * height)),
            6,
            (255, 0, 0),
            -1
        )

    else:
        previous_point = None
        smooth_x, smooth_y = None, None

    # 4. Camera instructions
    status = "DRAWING" if drawing else "PINCH TO DRAW"

    cv2.putText(
        frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if drawing else (0, 0, 255),
        2
    )

    cv2.putText(
        canvas,
        "DRAWING BOARD",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # 5. Display camera and board together
    combined = np.hstack((frame, canvas))

    cv2.imshow("Virtual Drawing Board", combined)

    # 6. Keyboard controls
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.ones(
            (height, width, 3),
            dtype=np.uint8
        ) * 255
        previous_point = None

    elif key == 27:
        break

    timestamp += 33

# 7. Release resources
cap.release()
detector.close()
cv2.destroyAllWindows()
