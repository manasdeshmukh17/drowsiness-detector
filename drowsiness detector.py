"""
Drowsiness Detector website (Python + Streamlit).
The browser sends camera video to this Python code, which checks for sleepiness.
Run on your PC:  streamlit run app.py
"""
import base64
import io
import os
import time
import urllib.request
import wave
from collections import deque

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# ---------------- Settings (change these to tune) ----------------
CALIBRATION_SECONDS = 5
EYES_CLOSED_SECONDS = 0.75
HEAD_DOWN_SECONDS = 1.0
NO_FACE_SECONDS = 3.0
PERCLOS_WINDOW = 60
PERCLOS_LIMIT = 0.15
YAWN_RATIO = 0.6
YAWN_SECONDS = 1.5
YAWN_LIMIT = 3

MODEL_FILE = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


@st.cache_resource
def get_model_path():
    if not os.path.exists(MODEL_FILE):
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    return MODEL_FILE


@st.cache_data
def alarm_html():
    """Build a loud siren sound and wrap it in an HTML audio tag."""
    rate = 44100
    t = np.linspace(0, 0.25, int(rate * 0.25), endpoint=False)
    high = np.sign(np.sin(2 * np.pi * 1800 * t))
    low = np.sign(np.sin(2 * np.pi * 1200 * t))
    data = (np.concatenate([high, low]) * 32000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.tobytes())
    sound = base64.b64encode(buffer.getvalue()).decode()
    return f'<audio autoplay loop src="data:audio/wav;base64,{sound}"></audio>'


def distance(a, b):
    return np.linalg.norm(a - b)


def eye_aspect_ratio(points, eye):
    p1, p2, p3, p4, p5, p6 = [points[i] for i in eye]
    return (distance(p2, p6) + distance(p3, p5)) / (2.0 * distance(p1, p4))


def held_for(condition, start, now):
    if not condition:
        return None, 0
    start = start or now
    return start, now - start


class Processor(VideoProcessorBase):
    """Gets each camera picture, checks the face, draws the result."""

    def __init__(self):
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=get_model_path()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.began = time.monotonic()
        self.last_ms = 0
        self.alarm = False          # the page reads this to start the sound
        self.message = ""
        self.reset()

    def reset(self):
        self.s = {
            "calib_start": None, "ears": [], "heads": [],
            "ear_limit": None, "head_base": None,
            "closed": None, "head": None, "lost": None, "yawn": None,
            "yawned": False, "yawns": deque(), "history": deque(),
        }

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        now = time.monotonic()
        ms = max(self.last_ms + 1, int((now - self.began) * 1000))
        self.last_ms = ms
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        result = self.detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)

        s = self.s
        reasons = []
        status = "No face found"

        if result.face_landmarks:
            s["lost"] = None
            pts = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]])
            ear = (eye_aspect_ratio(pts, LEFT_EYE) + eye_aspect_ratio(pts, RIGHT_EYE)) / 2
            mouth = distance(pts[13], pts[14]) / distance(pts[78], pts[308])
            eyes_y = (pts[33][1] + pts[263][1]) / 2
            head = (pts[1][1] - eyes_y) / (pts[152][1] - eyes_y + 1e-6)

            if s["ear_limit"] is None:
                s["calib_start"] = s["calib_start"] or now
                s["ears"].append(ear)
                s["heads"].append(head)
                status = "Calibrating: look at the camera, eyes open"
                if now - s["calib_start"] >= CALIBRATION_SECONDS:
                    s["ear_limit"] = np.median(s["ears"]) * 0.75
                    s["head_base"] = np.median(s["heads"])
            else:
                closed = ear < s["ear_limit"]
                s["closed"], secs = held_for(closed, s["closed"], now)
                if secs >= EYES_CLOSED_SECONDS:
                    reasons.append("EYES CLOSED")

                s["head"], secs = held_for(head > s["head_base"] + 0.12, s["head"], now)
                if secs >= HEAD_DOWN_SECONDS:
                    reasons.append("HEAD DROOPING")

                s["yawn"], secs = held_for(mouth > YAWN_RATIO, s["yawn"], now)
                if secs >= YAWN_SECONDS and not s["yawned"]:
                    s["yawns"].append(now)
                    s["yawned"] = True
                if mouth <= YAWN_RATIO:
                    s["yawned"] = False
                while s["yawns"] and now - s["yawns"][0] > 300:
                    s["yawns"].popleft()

                history = s["history"]
                history.append((now, closed))
                while now - history[0][0] > PERCLOS_WINDOW:
                    history.popleft()
                perclos = sum(c for _, c in history) / len(history)

                tired = []
                if now - history[0][0] > 30 and perclos > PERCLOS_LIMIT:
                    tired.append("eyes often closed")
                if len(s["yawns"]) >= YAWN_LIMIT:
                    tired.append("frequent yawning")
                status = f"Eye: {ear:.2f}  Closed: {perclos:.0%}  Yawns: {len(s['yawns'])}"
                if tired:
                    cv2.putText(img, "TIRED: take a break", (10, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        elif s["ear_limit"] is not None:
            s["lost"], secs = held_for(True, s["lost"], now)
            if secs >= NO_FACE_SECONDS:
                reasons.append("FACE NOT VISIBLE")

        self.alarm = bool(reasons)
        self.message = ("WAKE UP! " + ", ".join(reasons)) if reasons else status
        cv2.putText(img, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if reasons:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
            cv2.putText(img, "WAKE UP! " + ", ".join(reasons), (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ---------------- The web page ----------------
import html as _html

st.set_page_config(page_title="Drowsiness Detector", page_icon="😴", layout="centered")

st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.stApp {background: radial-gradient(circle at top, #1e2a4a 0%, #0b1020 70%); color: #e8ecf5;}
.block-container {padding-top: 2rem; max-width: 760px;}
.hero {text-align: center; padding: 1.2rem 0 0.4rem 0;}
.hero h1 {font-size: 2.6rem; margin: 0;
  background: linear-gradient(90deg, #6ee7ff, #a78bfa, #f472b6);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #9aa7c7; font-size: 1.05rem; margin-top: 0.4rem;}
.card {background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
  border-radius: 16px; padding: 14px 16px; height: 100%;}
.card b {color: #6ee7ff;}
.card span {color: #b8c3de; font-size: 0.92rem;}
video {border-radius: 16px; border: 2px solid rgba(110,231,255,0.5);
  box-shadow: 0 0 30px rgba(110,231,255,0.15);}
button {border-radius: 12px !important;}
.badge {text-align: center; font-size: 1.15rem; font-weight: 700; padding: 14px;
  border-radius: 14px; margin: 12px 0;}
.ok {background: rgba(34,197,94,0.18); border: 1px solid #22c55e; color: #86efac;}
.info {background: rgba(59,130,246,0.18); border: 1px solid #3b82f6; color: #93c5fd;}
.warn {background: rgba(245,158,11,0.18); border: 1px solid #f59e0b; color: #fcd34d;}
.alarm {background: #dc2626; border: 1px solid #fecaca; color: white;
  animation: flash 0.6s infinite alternate;}
@keyframes flash {from {opacity: 1;} to {opacity: 0.55;}}
.note {text-align: center; color: #7d8aab; font-size: 0.85rem; margin-top: 1.5rem;}
</style>
<div class="hero">
  <h1>😴 Drowsiness Detector</h1>
  <p>Your camera watches for sleepy eyes and nodding heads, and wakes you with a loud alarm.</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
c1.markdown('<div class="card"><b>1. Start</b><br><span>Turn the volume up, press START and allow the camera.</span></div>',
            unsafe_allow_html=True)
c2.markdown('<div class="card"><b>2. Calibrate</b><br><span>Look at the camera with eyes open for 5 seconds.</span></div>',
            unsafe_allow_html=True)
c3.markdown('<div class="card"><b>3. Stay safe</b><br><span>Closed eyes or a dropping head set off the alarm.</span></div>',
            unsafe_allow_html=True)

st.write("")
ctx = webrtc_streamer(
    key="drowsiness",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=Processor,
        rtc_configuration={"iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["turn:standard.relay.metered.ca:80",
                  "turn:standard.relay.metered.ca:443",
                  "turns:standard.relay.metered.ca:443?transport=tcp"],
         "username": st.secrets["TURN_USER"],
         "credential": st.secrets["TURN_PASS"]},
    ]},,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

badge_box = st.empty()
sound_box = st.empty()


def show_badge(message, alarm):
    if alarm:
        style = "alarm"
    elif message.startswith("Calibrating"):
        style = "info"
    elif message.startswith("No face"):
        style = "warn"
    else:
        style = "ok"
    text = _html.escape(message) if (alarm or style != "ok") else "✅ Watching: you look alert"
    badge_box.markdown(f'<div class="badge {style}">{text}</div>', unsafe_allow_html=True)


playing = False
while ctx.state.playing:
    processor = ctx.video_processor
    if processor:
        show_badge(processor.message or "Starting...", processor.alarm)
    wanted = bool(processor and processor.alarm)
    if wanted != playing:                     # only change when the state changes
        sound_box.markdown(alarm_html() if wanted else "", unsafe_allow_html=True)
        playing = wanted
    time.sleep(0.3)
sound_box.empty()
badge_box.empty()

st.markdown('<div class="note">Prototype for learning. Do not rely on it while driving: '
            'if you feel sleepy, stop and rest.</div>', unsafe_allow_html=True)
