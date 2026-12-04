
import cv2

from pose_detection import PoseDetector
from movement_analysis import MovementAnalyzer
from fall_detection import FallDetector
from alert_manager import AlertManager


class VideoAnalyzer:
    def __init__(self, send_alert_function):
        self.pose_detector = PoseDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.fall_detector = FallDetector()
        self.alert_manager = AlertManager(send_alert_function)

    def analyze_video(self, video_path):
        results = []
        frame_count = 0

        capture = cv2.VideoCapture(video_path)

        if not capture.isOpened():
            self.pose_detector.close()
            raise ValueError("Could not open the video file.")

        try:
            while True:
                success, frame = capture.read()

                if not success:
                    break

                frame_count += 1

                pose = self.pose_detector.detect_pose(frame)

                posture = self.movement_analyzer.analyze_movement(
                    pose
                )

                status = self.fall_detector.check_status(
                    posture
                )

                self.alert_manager.check_and_send(status)

                results.append({
                    "frame": frame_count,
                    "posture": posture,
                    "status": status
                })

        finally:
            capture.release()
            self.pose_detector.close()

        if frame_count == 0:
            raise ValueError("The video contains no readable frames.")

        return results
