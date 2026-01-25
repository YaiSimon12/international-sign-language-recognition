import streamlit as st
import numpy as np
import cv2
import json
import tempfile
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque

# ============================
# Streamlit Page Configuration
# ============================
st.set_page_config(
    page_title="International Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 International Sign Language Recognition System")
st.caption("Landmark-based LSTM Gesture Recognition")

# ============================
# Constants
# ============================
MAX_FRAMES = 30
FEATURE_DIM = 258  # Pose (132) + Hands (126)

# ============================
# Load Gesture Labels
# ============================
@st.cache_data
def load_gestures():
    with open("gestures.json", "r") as f:
        return json.load(f)

GESTURES = load_gestures()

# ============================
# Load Trained Model (cached)
# ============================
@st.cache_resource
def load_lstm_model():
    return load_model("model/my_ISLRS_model2.keras")

model = load_lstm_model()

# ============================
# MediaPipe Setup
# ============================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# ============================
# Landmark Extraction
# ============================
def extract_landmarks(results):
    pose = np.zeros(33 * 4)
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)

    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in results.pose_landmarks.landmark]).flatten()

    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark]).flatten()

    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark]).flatten()

    return np.concatenate([pose, lh, rh])

# ============================
# Prediction Function
# ============================
def predict_gesture(sequence):
    sequence = np.expand_dims(sequence, axis=0)
    prediction = model.predict(sequence, verbose=0)[0]
    gesture = list(GESTURES.keys())[np.argmax(prediction)]
    confidence = np.max(prediction)
    return gesture, confidence

# ============================
# UI – Video Upload
# ============================
st.subheader("📤 Upload Gesture Video")

uploaded_video = st.file_uploader(
    "Upload a short gesture video (MP4 / AVI)",
    type=["mp4", "avi", "mov"]
)

if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)
    sequence = deque(maxlen=MAX_FRAMES)

    stframe = st.empty()
    prediction_placeholder = st.empty()

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image_rgb)

            # Draw landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS
                )

            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS
                )

            keypoints = extract_landmarks(results)
            sequence.append(keypoints)

            # Display video
            stframe.image(frame, channels="BGR", use_column_width=True)

            # Predict when enough frames
            if len(sequence) == MAX_FRAMES:
                gesture, confidence = predict_gesture(np.array(sequence))
                prediction_placeholder.markdown(
                    f"### 🧠 Prediction: **{gesture}**  \n"
                    f"Confidence: **{confidence:.2f}**"
                )

    cap.release()

else:
    st.info("⬆️ Upload a gesture video to start recognition")

# ============================
# Footer
# ============================
st.markdown("---")
st.caption(
    "Final Year Project | Landmark-Based LSTM for International Sign Language Recognition"
)
