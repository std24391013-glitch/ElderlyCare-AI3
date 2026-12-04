
class MovementAnalyzer:
    def analyze_movement(self, pose):
        if pose is None:
            return "Unknown"

        landmarks = pose.landmark

        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]

        required_points = [
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip
        ]

        if any(point.visibility < 0.6 for point in required_points):
            return "Unknown"

        shoulder_x = (
            left_shoulder.x + right_shoulder.x
        ) / 2

        shoulder_y = (
            left_shoulder.y + right_shoulder.y
        ) / 2

        hip_x = (
            left_hip.x + right_hip.x
        ) / 2

        hip_y = (
            left_hip.y + right_hip.y
        ) / 2

        horizontal = abs(shoulder_x - hip_x)
        vertical = abs(shoulder_y - hip_y)

        if horizontal > vertical * 1.5:
            return "Possibly Horizontal"

        if vertical > horizontal * 1.5:
            return "Possibly Upright"

        return "Uncertain"
