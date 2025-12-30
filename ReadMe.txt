International Sign Language Recognition System

Final Year Graduation Project

1- Overview

This project implements a real-time International Sign Language (ISL) recognition system using MediaPipe Holistic landmark extraction and a deep LSTM neural network. The system captures pose and hand landmarks from live video, extracts normalized spatio-temporal features, and classifies sign gestures using a trained sequence model.

The work was developed as a Final Year Graduation Project and includes full experimental implementation, training logs, evaluation metrics, and real-time inference.

2- Objectives

Capture pose and hand landmarks using MediaPipe Holistic

Extract robust sequence-based keypoint features

Train an LSTM-based deep learning model for gesture recognition

Evaluate performance using accuracy curves and confusion matrix

Perform real-time ISL gesture recognition via webcam



3- System Pipeline
Video Input
   ↓
MediaPipe Holistic Landmark Extraction
   ↓
Keypoint Normalization & Sequence Formation (30 frames)
   ↓
LSTM Neural Network
   ↓
Softmax Gesture Classification









4- Technologies Used

Python 3.9+

TensorFlow 2.15

MediaPipe

OpenCV

NumPy

Scikit-learn

Matplotlib & Seaborn

Graphviz / pydot (for model visualization)




5- Installation & Dependencies
I- Create Virtual Environment (Recommended)
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows

II- Install Required Libraries
pip install tensorflow==2.15.0 mediapipe opencv-python scikit-learn matplotlib scipy seaborn pydot graphviz




6- Project Structure
International-Sign-Language-Recognition/
│
├── MP_Data/                     # Collected landmark sequences
│   └── gesture_name/
│       └── sequence_id/
│           └── frame.npy
│
├── Logs/                        # TensorBoard training logs
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   └── lstm_architecture.png
│
├── models/
│   ├── my_ISLRS_model2.keras
│   └── action_updated11.h5
│
├── train_and_test.ipynb / .py   # Training & evaluation code
├── realtime_inference.py
├── README.md
└── requirements.txt






7- Dataset Description

Custom dataset collected using a webcam

Each gesture consists of:

40 video sequences

30 frames per sequence

Each frame contains:

Pose landmarks (33 × 4)

Left hand landmarks (21 × 3)

Right hand landmarks (21 × 3)

Final feature dimension per frame: 258






8- Data Collection

Run the data collection script and input gesture names:

Enter gesture names separated by commas (e.g. hello,thanks,iloveyou)


Landmark sequences are automatically saved as .npy files in MP_Data/.









9- Model Architecture

3 LSTM layers (64 → 128 → 64 units)

Batch Normalization

Dropout (0.2)

Fully Connected Layers

Softmax Output Layer

Optimizer: Adam (lr = 0.0005)
Loss Function: Categorical Cross-Entropy







10- Model Training
model.fit(
    X_train,
    y_train,
    epochs=500,
    validation_data=(X_test, y_test),
    callbacks=[TensorBoard, EarlyStopping]
)


Early stopping applied to avoid overfitting

Training monitored via TensorBoard






12- Evaluation Metrics

Training & Validation Accuracy

Training & Validation Loss

Confusion Matrix

Per-class accuracy

Classification report (Precision, Recall, F1-score)







13- Real-Time Gesture Recognition

To test the trained model in real time:

python realtime_inference.py


Webcam-based prediction

Confidence threshold = 0.8

Temporal smoothing applied to predictions

Displays predicted gesture and confidence score

Press q to exit.







14- Visualization

Landmark connections (pose + hands)

Training curves

Confusion matrix heatmap

LSTM architecture diagram

All figures are suitable for thesis and defense presentation.








📂 Experimental Evidence Availability

All experimental artifacts — including source code, trained models, training logs, evaluation plots, and confusion matrices — are fully available in this repository to ensure reproducibility, transparency, and verification of the reported results.

🎓 Academic Context

This project was conducted as a Final Year Graduation Project and demonstrates the application of deep learning and computer vision techniques for sign language recognition.

👤 Author

Serigo Simon
Final Year Student
International Sign Language Recognition System

📜 License

This project is released for academic and research purposes only.