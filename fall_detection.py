
import time


class FallDetector:
    def __init__(self, horizontal_duration=2.0):
        self.horizontal_duration = horizontal_duration
        self.horizontal_start_time = None

    def check_status(self, posture):
        if posture in ["Unknown", "Uncertain"]:
            self.horizontal_start_time = None
            return "Insufficient Data"

        if posture == "Possibly Horizontal":
            if self.horizontal_start_time is None:
                self.horizontal_start_time = time.time()

            elapsed_time = (
                time.time() - self.horizontal_start_time
            )

            if elapsed_time >= self.horizontal_duration:
                return "Check Required"

            return "Normal Monitoring"

        self.horizontal_start_time = None
        return "Normal Monitoring"

    def reset(self):
        self.horizontal_start_time = None
