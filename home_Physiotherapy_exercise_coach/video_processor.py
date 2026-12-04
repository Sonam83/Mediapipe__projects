
import cv2
import time
import mediapipe as mp
import av

from streamlit_webrtc import VideoProcessorBase

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from exercise_logic import (
    ExerciseCounter,
    get_exercise_angle,
    get_form_feedback
)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_PATH = "assets/pose_landmarker_lite.task"


# --------------------------------------------------
# POSE CONNECTIONS
# --------------------------------------------------

POSE_CONNECTIONS = [

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 23),
    (12, 24),

    (23, 24),

    (23, 25),
    (25, 27),

    (24, 26),
    (26, 28)

]


# --------------------------------------------------
# EXERCISE VIDEO PROCESSOR
# --------------------------------------------------

class ExerciseVideoProcessor(VideoProcessorBase):

    def __init__(self, exercise="Squats"):

        self.exercise = exercise

        self.counter = ExerciseCounter(exercise)

        self.start_time = time.monotonic()

        self.knee_angle = 0.0

        self.reps = 0

        self.state = "START"

        self.feedback = "Stand in front of the camera"

        self.feedback_version = 1

        self.safety_message = (
            "Stop exercising if you experience pain, "
            "dizziness or discomfort."
        )

        self.pose_detected = False


        # ------------------------------------------
        # MEDIAPIPE MODEL INITIALIZATION
        # ------------------------------------------

        base_options = python.BaseOptions(
            model_asset_path=MODEL_PATH
        )

        options = vision.PoseLandmarkerOptions(

            base_options=base_options,

            running_mode=vision.RunningMode.VIDEO,

            num_poses=1,

            min_pose_detection_confidence=0.5,

            min_tracking_confidence=0.5

        )

        self.detector = vision.PoseLandmarker.create_from_options(
            options
        )


    # --------------------------------------------------
    # UPDATE FEEDBACK
    # --------------------------------------------------

    def set_feedback(self, message):

        if message != self.feedback:

            self.feedback = message

            self.feedback_version += 1


    # --------------------------------------------------
    # PROCESS VIDEO FRAMES
    # --------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        timestamp = int(
            (time.monotonic() - self.start_time) * 1000
        )


        # ------------------------------------------
        # IMAGE CONVERSION
        # ------------------------------------------

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_image

        )


        # ------------------------------------------
        # POSE DETECTION
        # ------------------------------------------

        results = self.detector.detect_for_video(

            mp_image,

            timestamp

        )


        if results.pose_landmarks:

            landmarks = results.pose_landmarks[0]

            self.pose_detected = True

            height, width, _ = image.shape


            # --------------------------------------
            # DRAW BODY CONNECTIONS
            # --------------------------------------

            for start, end in POSE_CONNECTIONS:

                p1 = landmarks[start]

                p2 = landmarks[end]

                if (

                    p1.visibility > 0.5

                    and p2.visibility > 0.5

                ):

                    pt1 = (

                        int(p1.x * width),

                        int(p1.y * height)

                    )

                    pt2 = (

                        int(p2.x * width),

                        int(p2.y * height)

                    )

                    cv2.line(

                        image,

                        pt1,

                        pt2,

                        (0, 255, 255),

                        3

                    )


            # --------------------------------------
            # DRAW BODY LANDMARKS
            # --------------------------------------

            for point in landmarks:

                if point.visibility > 0.5:

                    cv2.circle(

                        image,

                        (

                            int(point.x * width),

                            int(point.y * height)

                        ),

                        5,

                        (255, 0, 255),

                        -1

                    )


            # --------------------------------------
            # REQUIRED LANDMARKS
            # --------------------------------------

            required = {

                "Squats": [
                    23, 25, 27,
                    24, 26, 28
                ],

                "Shoulder Raises": [
                    23, 11, 13,
                    24, 12, 14
                ],

                "Seated Knee Extensions": [
                    23, 25, 27,
                    24, 26, 28
                ]

            }


            # --------------------------------------
            # CHECK LANDMARK VISIBILITY
            # --------------------------------------

            visible = all(

                landmarks[i].visibility > 0.5

                for i in required[self.exercise]

            )


            if visible:

                # Calculate exercise angle

                angle = get_exercise_angle(

                    landmarks,

                    self.exercise

                )


                # Update repetition counter

                self.reps, self.state = self.counter.update(
                    angle
                )


                self.knee_angle = angle


                # Generate exercise feedback

                message = get_form_feedback(

                    self.exercise,

                    angle,

                    self.state

                )


                self.set_feedback(message)


            else:

                self.set_feedback(
                    "Move into camera view"
                )


        else:

            self.pose_detected = False

            self.knee_angle = 0

            self.set_feedback(
                "No person detected"
            )


        # ------------------------------------------
        # DISPLAY EXERCISE INFORMATION
        # ------------------------------------------

        cv2.putText(

            image,

            f"Exercise: {self.exercise}",

            (20, 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 0),

            2

        )


        cv2.putText(

            image,

            f"Reps: {self.reps}",

            (20, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0, 255, 0),

            2

        )


        cv2.putText(

            image,

            f"Angle: {self.knee_angle:.1f}",

            (20, 115),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 255),

            2

        )


        cv2.putText(

            image,

            f"Feedback: {self.feedback}",

            (20, 155),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (255, 255, 255),

            2

        )


        # ------------------------------------------
        # RETURN PROCESSED FRAME
        # ------------------------------------------

        return av.VideoFrame.from_ndarray(

            image,

            format="bgr24"

        )


    # --------------------------------------------------
    # CLOSE MEDIAPIPE DETECTOR
    # --------------------------------------------------

    def close(self):

        self.detector.close()
