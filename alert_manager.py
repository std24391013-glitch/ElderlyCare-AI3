
class AlertManager:
    def __init__(self, send_alert_function):
        self.send_alert_function = send_alert_function
        self.alert_sent = False

    def check_and_send(self, status):
        if status == "Check Required":
            if not self.alert_sent:
                message = (
                    "ElderlyCare AI Alert\n"
                    "A person has remained in a possibly "
                    "horizontal position. Please check on them."
                )

                try:
                    self.send_alert_function(message)
                    self.alert_sent = True
                    return True
                except Exception as error:
                    print("Alert sending failed:", error)
                    return False

        else:
            self.alert_sent = False

        return False
