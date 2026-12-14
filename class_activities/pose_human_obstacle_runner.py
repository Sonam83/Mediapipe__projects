import cv2
import mediapipe as mp
import random

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------------------------------
# 1. LOAD POSE LANDMARKER MODEL
# -------------------------------

MODEL_PATH = "pose_landmarker_full.task"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

detector = vision.PoseLandmarker.create_from_options(options)

# -------------------------------
# 2. GAME SETTINGS
# -------------------------------

cap = cv2.VideoCapture(0)

timestamp = 0
frame_count = 0

score = 0
game_over = False

player_lane = 1  # 0 = left, 1 = middle, 2 = right

obstacles = []

POSE_CONNECTIONS = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 12),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

# -------------------------------
# 3. GAME LOOP
# -------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    timestamp += 33
    frame_count += 1

    # -------------------------------
    # 4. DETECT BODY POSITION
    # -------------------------------

    if result.pose_landmarks and not game_over:

        pose = result.pose_landmarks[0]

        # Shoulder and hip landmarks
        left_shoulder = pose[11]
        right_shoulder = pose[12]
        left_hip = pose[23]
        right_hip = pose[24]

        # Calculate body centre
        body_center_x = (
            left_shoulder.x +
            right_shoulder.x +
            left_hip.x +
            right_hip.x
        ) / 4

        # Convert body position into 3 lanes
        if body_center_x < 0.38:
            player_lane = 0

        elif body_center_x > 0.62:
            player_lane = 2

        else:
            player_lane = 1

        # Draw pose landmarks
        points = []

        for landmark in pose:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 0, 0),
                2
            )

        for x, y in points:
            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

    # -------------------------------
    # 5. CREATE OBSTACLES
    # -------------------------------

    if not game_over:

        if frame_count % 45 == 0:

            obstacles.append({
                "lane": random.randint(0, 2),
                "y": -60
            })

        # -------------------------------
        # 6. MOVE OBSTACLES
        # -------------------------------

        for obstacle in obstacles:
            obstacle["y"] += 8

        # -------------------------------
        # 7. COLLISION DETECTION
        # -------------------------------

        player_y = h - 110

        for obstacle in obstacles:

            if (
                obstacle["lane"] == player_lane
                and player_y <= obstacle["y"] + 50
                and player_y + 50 >= obstacle["y"]
            ):
                game_over = True

        # Increase score when obstacles pass
        for obstacle in obstacles:
            if obstacle["y"] > h:
                score += 1

        obstacles = [
            obstacle for obstacle in obstacles
            if obstacle["y"] < h
        ]

    # -------------------------------
    # 8. DRAW GAME ENVIRONMENT
    # -------------------------------

    lane_width = w // 3

    # Lane boundaries
    cv2.line(
        frame,
        (lane_width, 0),
        (lane_width, h),
        (150, 150, 150),
        2
    )

    cv2.line(
        frame,
        (2 * lane_width, 0),
        (2 * lane_width, h),
        (150, 150, 150),
        2
    )

    # Draw player
    player_x = player_lane * lane_width + lane_width // 2
    player_y = h - 110

    cv2.rectangle(
        frame,
        (player_x - 25, player_y - 25),
        (player_x + 25, player_y + 25),
        (0, 255, 255),
        -1
    )

    # Draw obstacles
    for obstacle in obstacles:

        obstacle_x = (
            obstacle["lane"] * lane_width
            + lane_width // 2
        )

        cv2.rectangle(
            frame,
            (obstacle_x - 30, obstacle["y"]),
            (obstacle_x + 30, obstacle["y"] + 50),
            (0, 0, 255),
            -1
        )

    # -------------------------------
    # 9. DISPLAY SCORE
    # -------------------------------

    cv2.putText(
        frame,
        f"Score: {score}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "LEAN LEFT | CENTER | LEAN RIGHT",
        (20, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # -------------------------------
    # 10. GAME OVER SCREEN
    # -------------------------------

    if game_over:

        cv2.putText(
            frame,
            "GAME OVER!",
            (w // 2 - 150, h // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            f"Final Score: {score}",
            (w // 2 - 130, h // 2 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Press R to Restart | ESC to Exit",
            (w // 2 - 190, h // 2 + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    cv2.imshow("Human Obstacle Runner", frame)

    # -------------------------------
    # 11. KEYBOARD CONTROLS
    # -------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

    if key == ord("r") and game_over:

        score = 0
        obstacles = []
        player_lane = 1
        frame_count = 0
        game_over = False

cap.release()
detector.close()
cv2.destroyAllWindows()
