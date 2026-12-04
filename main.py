
import os
import tempfile
import time
import requests
import cv2
import av
import mediapipe as mp
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)

from pose_detection import PoseDetector
from movement_analysis import MovementAnalyzer
from fall_detection import FallDetector
from alert_manager import AlertManager
from video_analyzer import VideoAnalyzer


st.set_page_config(
    page_title="ElderlyCare AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


def send_alert(message):
    token = st.secrets["TG_TOKEN"]
    chat_id = st.secrets["CHAT_ID"]

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    response = requests.post(
        url,
        data={
            "chat_id": chat_id,
            "text": message
        },
        timeout=20
    )

    response.raise_for_status()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Cairo', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, #123b58 0%, transparent 35%),
        linear-gradient(135deg, #061326, #020817);
    color: #eaf6ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2440, #061326);
}

h1, h2, h3, p, label {
    color: #eaf6ff;
}

.card {
    background: rgba(11, 36, 64, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 18px;
}

.stButton > button {
    background: linear-gradient(90deg, #06b6d4, #2563eb);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 700;
}

[data-testid="stFileUploader"] {
    background: rgba(11, 36, 64, 0.7);
    border: 1px solid #0891b2;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: rgba(11, 36, 64, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 14px;
    padding: 16px;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# -------------------------
# Telegram helper
# -------------------------

def safe_send_alert(message):
    try:
        send_alert(message)
        return True
    except Exception as error:
        print("Telegram alert failed:", error)
        return False


# -------------------------
# Live camera processor
# -------------------------

class LiveCameraProcessor(VideoProcessorBase):
    def __init__(self):
        self.pose_detector = PoseDetector()
        self.movement_analyzer = MovementAnalyzer()
        self.fall_detector = FallDetector()
        self.alert_manager = AlertManager(safe_send_alert)

        self.posture = "Unknown"
        self.status = "Insufficient Data"

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        pose = self.pose_detector.detect_pose(image)

        self.posture = self.movement_analyzer.analyze_movement(
            pose
        )

        self.status = self.fall_detector.check_status(
            self.posture
        )

        self.alert_manager.check_and_send(self.status)

        if pose is not None:
            landmarks = pose.landmark

            connections = [
                (11, 12), (11, 13), (13, 15),
                (12, 14), (14, 16), (11, 23),
                (12, 24), (23, 24), (23, 25),
                (25, 27), (24, 26), (26, 28),
                (27, 29), (29, 31), (28, 30),
                (30, 32)
            ]

            height, width = image.shape[:2]

            for start, end in connections:
                point_a = landmarks[start]
                point_b = landmarks[end]

                if point_a.visibility > 0.5 and point_b.visibility > 0.5:
                    x1 = int(point_a.x * width)
                    y1 = int(point_a.y * height)
                    x2 = int(point_b.x * width)
                    y2 = int(point_b.y * height)

                    cv2.line(
                        image,
                        (x1, y1),
                        (x2, y2),
                        (255, 200, 0),
                        3
                    )

            for point in landmarks:
                if point.visibility > 0.5:
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        image,
                        (x, y),
                        5,
                        (0, 255, 255),
                        -1
                    )

        cv2.putText(
            image,
            f"Posture: {self.posture}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            f"Status: {self.status}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# -------------------------
# Sidebar
# -------------------------

with st.sidebar:
    st.markdown("# ElderlyCare AI")
    st.caption("AI HEALTH MONITORING")

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "الرئيسية",
            "تحليل الفيديو",
            "الكاميرا المباشرة",
            "حول النظام"
        ],
        key="page_choice"
    )


# -------------------------
# Home page
# -------------------------

if page == "الرئيسية":
    st.title("Welcome to ElderlyCare AI")
    st.write("Choose your monitoring method")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="card">
                <h2>Upload Video</h2>
                <p>Analyze a recorded video.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button("Choose Video"):
            st.session_state.page_choice = "تحليل الفيديو"
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="card">
                <h2>Live Camera</h2>
                <p>Monitor using your camera.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button("Open Camera"):
            st.session_state.page_choice = "الكاميرا المباشرة"
            st.rerun()


# -------------------------
# Video analysis page
# -------------------------

elif page == "تحليل الفيديو":
    st.title("Video Analysis")
    st.write("Upload a video to analyze body posture.")

    uploaded_file = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file is not None:
        st.video(uploaded_file)

        if st.button("Analyze Video"):
            temporary_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=os.path.splitext(uploaded_file.name)[1]
                ) as temporary_file:
                    temporary_file.write(uploaded_file.getbuffer())
                    temporary_path = temporary_file.name

                analyzer = VideoAnalyzer(safe_send_alert)

                with st.spinner("Analyzing video..."):
                    results = analyzer.analyze_video(temporary_path)

                total_frames = len(results)
                last_posture = results[-1]["posture"]
                last_status = results[-1]["status"]

                col1, col2, col3 = st.columns(3)

                col1.metric("Analyzed Frames", total_frames)
                col2.metric("Last Posture", last_posture)
                col3.metric("System Status", last_status)

                if last_status == "Check Required":
                    st.warning(
                        "A possibly horizontal position continued. "
                        "Please check on the person."
                    )
                elif last_status == "Insufficient Data":
                    st.info("There was not enough clear posture data.")
                else:
                    st.success("Analysis completed.")

                st.subheader("Analysis Results")
                st.dataframe(results, use_container_width=True)

            except Exception as error:
                st.error(f"Analysis failed: {error}")

            finally:
                if temporary_path and os.path.exists(temporary_path):
                    os.remove(temporary_path)


# -------------------------
# Live camera page
# -------------------------

elif page == "الكاميرا المباشرة":
    st.title("Live Camera")
    st.write("Choose the camera you want to use.")

    camera_choice = st.selectbox(
        "Camera",
        ["Front Camera", "Back Camera"]
    )

    media_constraints = {
        "video": {
            "facingMode": (
                "user" if camera_choice == "Front Camera"
                else "environment"
            ),
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 20}
        },
        "audio": False
    }

    webrtc_streamer(
        key="elderlycare-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        media_stream_constraints=media_constraints,
        video_processor_factory=LiveCameraProcessor,
        async_processing=True
    )

    st.info(
        "The system provides posture-monitoring alerts. "
        "A human should verify any alert."
    )


# -------------------------
# About page
# -------------------------

elif page == "حول النظام":
    st.title("About ElderlyCare AI")

    st.markdown(
        """
        <div class="card">
            <h2>About the Project</h2>
            <p>
                ElderlyCare AI is an AI-powered monitoring system
                designed to analyze body posture and notify a
                caregiver when a situation requires human attention.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Technologies Used")

    st.write("- Python")
    st.write("- MediaPipe Pose")
    st.write("- OpenCV")
    st.write("- Streamlit")
    st.write("- Streamlit WebRTC")
    st.write("- Telegram Bot API")

