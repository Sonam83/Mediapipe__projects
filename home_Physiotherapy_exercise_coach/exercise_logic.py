
import math


# MediaPipe Pose landmark indices
LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


def calculate_angle(a, b, c):
    """Calculate the angle ABC in degrees."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    cross = ba[0] * bc[1] - ba[1] * bc[0]

    return abs(math.degrees(math.atan2(cross, dot)))


def landmark_point(landmarks, index):
    point = landmarks[index]
    return (point.x, point.y)


def get_joint_angle(landmarks, a, b, c):
    """Get an angle using three MediaPipe landmarks."""
    return calculate_angle(
        landmark_point(landmarks, a),
        landmark_point(landmarks, b),
        landmark_point(landmarks, c)
    )


def get_exercise_angle(landmarks, exercise):
    """Calculate the relevant exercise angle from visible landmarks."""

    if exercise == "Squats":
        left = get_joint_angle(landmarks, 23, 25, 27)
        right = get_joint_angle(landmarks, 24, 26, 28)
        return (left + right) / 2

    elif exercise == "Bicep Curls":
        left = get_joint_angle(landmarks, 11, 13, 15)
        right = get_joint_angle(landmarks, 12, 14, 16)
        return (left + right) / 2

    elif exercise == "Shoulder Raises":
        left = get_joint_angle(landmarks, 23, 11, 13)
        right = get_joint_angle(landmarks, 24, 12, 14)
        return (left + right) / 2

    return 0


class ExerciseCounter:
    """Repetition counter for the three supported exercises."""

    def __init__(self, exercise):
        self.exercise = exercise
        self.reps = 0
        self.state = "START"
        self.last_rep_time = 0

    def update(self, angle):
        if self.exercise == "Squats":
            # Straight knee -> bent knee -> straight knee
            if angle < 110 and self.state in ["START", "UP"]:
                self.state = "DOWN"

            elif angle > 160 and self.state == "DOWN":
                self.state = "UP"
                self.reps += 1

        elif self.exercise == "Bicep Curls":
            # Straight elbow -> flexed elbow -> straight elbow
            if angle < 75 and self.state in ["START", "DOWN"]:
                self.state = "UP"

            elif angle > 150 and self.state == "UP":
                self.state = "DOWN"
                self.reps += 1

        elif self.exercise == "Shoulder Raises":
            # Arm down -> arm raised -> arm down
            if angle > 60 and self.state in ["START", "DOWN"]:
                self.state = "UP"

            elif angle < 20 and self.state == "UP":
                self.state = "DOWN"
                self.reps += 1

        return self.reps, self.state


def get_form_feedback(exercise, angle, state):
    """Provide simple rule-based exercise guidance."""

    if exercise == "Squats":
        if angle > 160:
            return "Stand straight"
        elif 90 <= angle <= 110:
            return "Good squat depth - within demo range"
        elif angle < 90:
            return "Deep squat - follow prescribed comfort range"
        return "Bend your knees a little more"

    elif exercise == "Bicep Curls":
        if angle > 150:
            return "Extend your arm"
        elif angle < 75:
            return "Good curl position - within demo range"
        return "Continue bending your elbow"

    elif exercise == "Shoulder Raises":
        if angle < 20:
            return "Lower your arms"
        elif 60 <= angle <= 90:
            return "Good shoulder raise - within demo range"
        elif angle > 90:
            return "Raise no further for this demo"
        return "Raise your arm gradually"

    return "Keep exercising at a comfortable pace"
