import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import os
from PIL import Image
import tempfile

# Page configuration
st.set_page_config(
    page_title="ISL Recognition System",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
MAX_FRAMES = 30
THRESHOLD = 0.8

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
        padding: 10px;
        border-radius: 5px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffffff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Helper Functions
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_face_mesh.FACEMESH_TESSELATION,
            mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
        )
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
        )
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
        )

def normalize_hand(hand):
    hand = hand.reshape(21, 3)
    hand -= hand[0]
    scale = np.linalg.norm(hand[9]) + 1e-6
    hand /= scale
    return hand.flatten()

def extract_keypoints(results):
    pose = np.array(
        [[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]
    ).flatten() if results.pose_landmarks else np.zeros(33 * 4)
    
    lh = np.array(
        [[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]
    ).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    lh = normalize_hand(lh) if results.left_hand_landmarks else lh
    
    rh = np.array(
        [[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]
    ).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    rh = normalize_hand(rh) if results.right_hand_landmarks else rh
    
    return np.concatenate([pose, lh, rh])

@st.cache_resource
def load_isl_model(model_path):
    """Load the trained model"""
    try:
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_actions(data_path=None, config_file=None):
    """Load action labels from MP_Data directory or config file"""
    try:
        # Option 1: Load from config file (JSON)
        if config_file and os.path.exists(config_file):
            import json
            with open(config_file, 'r') as f:
                config = json.load(f)
                actions = config.get('gestures', [])
        # Option 2: Load from MP_Data directory
        elif data_path and os.path.exists(data_path):
            actions = sorted([
                d for d in os.listdir(data_path)
                if os.path.isdir(os.path.join(data_path, d))
            ])
        else:
            st.error("No gesture source found. Provide either config file or MP_Data path.")
            return [], {}, {}
        
        label_map = {label: idx for idx, label in enumerate(actions)}
        inv_label_map = {idx: label for label, idx in label_map.items()}
        return actions, label_map, inv_label_map
    except Exception as e:
        st.error(f"Error loading actions: {e}")
        return [], {}, {}

# Sidebar
st.sidebar.title("🤟 ISL Recognition System")
st.sidebar.markdown("---")

# Model and data path inputs
st.sidebar.subheader("Configuration")

# Config file option (NEW!)
use_config = st.sidebar.checkbox("Use Config File", value=False, 
                                  help="Use gestures.json instead of MP_Data folder")

if use_config:
    config_file = st.sidebar.text_input(
        "Config File Path",
        value="gestures.json",
        help="JSON file containing gesture names"
    )
    data_path = None
else:
    data_path = st.sidebar.text_input(
        "Data Path (MP_Data)",
        value="MP_Data",
        help="Path to your MP_Data directory containing gestures"
    )
    config_file = None

model_path = st.sidebar.text_input(
    "Model Path (.keras or .h5)",
    value="my_ISLRS_model2.keras",
    help="Path to your trained model file"
)

threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.8,
    step=0.05,
    help="Minimum confidence to accept a prediction"
)

st.sidebar.markdown("---")
st.sidebar.subheader("About")
st.sidebar.info(
    """
    This system recognizes International Sign Language gestures 
    using LSTM deep learning and MediaPipe pose estimation.
    
    **Features:**
    - Real-time webcam recognition
    - Video file upload support
    - Confidence scoring
    - Gesture history tracking
    """
)

# Main content
st.title("🤟 International Sign Language Recognition System")
st.markdown("### Real-time gesture recognition powered by AI")

# Check if model and data paths exist
if not os.path.exists(model_path):
    st.error(f"❌ Model file not found: {model_path}")
    st.info("Please upload your trained model file or update the path in the sidebar.")
    uploaded_model = st.file_uploader("Upload Model File", type=['h5', 'keras'])
    if uploaded_model:
        with open(model_path, 'wb') as f:
            f.write(uploaded_model.getbuffer())
        st.success("Model uploaded successfully!")
        st.experimental_rerun()
    st.stop()

# Check data source
if use_config:
    if not os.path.exists(config_file):
        st.error(f"❌ Config file not found: {config_file}")
        st.info("Please create a gestures.json file with your gesture names.")
        st.code('''
{
  "gestures": ["hello", "thanks", "iloveyou", "yes", "no", ...]
}
        ''', language='json')
        st.stop()
else:
    if not os.path.exists(data_path):
        st.error(f"❌ Data directory not found: {data_path}")
        st.info("Please create the MP_Data directory or use config file option.")
        st.stop()

# Load model and actions
model = load_isl_model(model_path)
actions, label_map, inv_label_map = load_actions(data_path, config_file)

if model is None or len(actions) == 0:
    st.error("Failed to initialize the system. Please check your model and data paths.")
    st.stop()

st.success(f"✅ Model loaded successfully! Recognizing {len(actions)} gestures.")

# Display available gestures
with st.expander("📋 Available Gestures", expanded=False):
    cols = st.columns(5)
    for idx, action in enumerate(actions):
        cols[idx % 5].markdown(f"- **{action}**")

# Tabs for different modes
tab1, tab2 = st.tabs(["📹 Webcam Recognition", "📁 Video Upload"])

# Tab 1: Webcam Recognition
with tab1:
    st.markdown("### Live Webcam Recognition")
    st.info("Click 'Start Recognition' to begin detecting gestures from your webcam.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        frame_placeholder = st.empty()
    
    with col2:
        st.markdown("#### 📊 Prediction Results")
        prediction_placeholder = st.empty()
        confidence_placeholder = st.empty()
        history_placeholder = st.empty()
    
    start_button = st.button("🎥 Start Recognition", key="start_webcam")
    stop_button = st.button("⏹️ Stop Recognition", key="stop_webcam")
    
    if 'webcam_running' not in st.session_state:
        st.session_state.webcam_running = False
    
    if start_button:
        st.session_state.webcam_running = True
    
    if stop_button:
        st.session_state.webcam_running = False
    
    if st.session_state.webcam_running:
        sequence = []
        sentence = []
        
        cap = cv2.VideoCapture(0)
        
        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as holistic:
            
            while st.session_state.webcam_running:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to access webcam")
                    break
                
                # Process frame
                image, results = mediapipe_detection(frame, holistic)
                draw_styled_landmarks(image, results)
                
                # Extract keypoints
                keypoints = extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-MAX_FRAMES:]
                
                predicted_gesture = ""
                confidence = 0.0
                
                # Make prediction
                if len(sequence) == MAX_FRAMES:
                    res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                    predicted_class = int(np.argmax(res))
                    confidence = float(res[predicted_class])
                    predicted_gesture = inv_label_map.get(predicted_class, "")
                    
                    if confidence > threshold and predicted_gesture:
                        if len(sentence) == 0 or predicted_gesture != sentence[-1]:
                            sentence.append(predicted_gesture)
                    
                    sentence = sentence[-5:]
                
                # Add prediction overlay
                cv2.rectangle(image, (0, 0), (640, 60), (0, 0, 0), -1)
                if predicted_gesture:
                    color = (0, 255, 0) if confidence > threshold else (0, 165, 255)
                    cv2.putText(
                        image,
                        f"Gesture: {predicted_gesture} ({confidence:.2f})",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        color,
                        2,
                        cv2.LINE_AA
                    )
                
                # Display frame
                frame_placeholder.image(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_column_width=True
                )
                
                # Update prediction info
                if predicted_gesture:
                    prediction_placeholder.markdown(
                        f"<div class='prediction-box'>"
                        f"<h3>Current Gesture: {predicted_gesture}</h3>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    confidence_placeholder.progress(confidence)
                
                if sentence:
                    history_placeholder.markdown(
                        f"**Recent Gestures:** {' → '.join(sentence)}"
                    )
        
        cap.release()

# Tab 2: Video Upload
with tab2:
    st.markdown("### Upload Video for Recognition")
    
    uploaded_video = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'])
    
    if uploaded_video is not None:
        # Save uploaded video to temporary file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        
        st.video(uploaded_video)
        
        if st.button("🔍 Analyze Video"):
            sequence = []
            all_predictions = []
            
            cap = cv2.VideoCapture(tfile.name)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            result_placeholder = st.empty()
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = 0
            
            with mp_holistic.Holistic(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as holistic:
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    progress_bar.progress(frame_count / total_frames)
                    status_text.text(f"Processing frame {frame_count}/{total_frames}")
                    
                    image, results = mediapipe_detection(frame, holistic)
                    keypoints = extract_keypoints(results)
                    sequence.append(keypoints)
                    sequence = sequence[-MAX_FRAMES:]
                    
                    if len(sequence) == MAX_FRAMES:
                        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                        predicted_class = int(np.argmax(res))
                        confidence = float(res[predicted_class])
                        predicted_gesture = inv_label_map.get(predicted_class, "")
                        
                        if confidence > threshold and predicted_gesture:
                            all_predictions.append(predicted_gesture)
            
            cap.release()
            
            # Display results
            status_text.text("✅ Analysis complete!")
            
            if all_predictions:
                unique_gestures = list(set(all_predictions))
                gesture_counts = {g: all_predictions.count(g) for g in unique_gestures}
                
                result_placeholder.markdown("### 📊 Analysis Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Detected Gestures:")
                    for gesture in unique_gestures:
                        st.markdown(f"- **{gesture}** (detected {gesture_counts[gesture]} times)")
                
                with col2:
                    st.markdown("#### Gesture Sequence:")
                    st.write(" → ".join(all_predictions[:10]))
                    if len(all_predictions) > 10:
                        st.write(f"... and {len(all_predictions) - 10} more")
            else:
                result_placeholder.warning("No gestures detected with sufficient confidence.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit, TensorFlow, and MediaPipe</p>
        <p>International Sign Language Recognition System © 2025</p>
    </div>
    """,
    unsafe_allow_html=True
)
