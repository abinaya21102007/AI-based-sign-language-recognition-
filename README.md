# SignSense AI — Real-Time Sign Language Recognition

An end-to-end machine learning and computer vision application that recognizes American Sign Language (ASL) hand gestures from 21-keypoint 3D hand landmarks. Built entirely with free, open-source Python libraries and packaged with ready-to-run landmark data.

## Overview

SignSense AI converts raw 21-point 3D hand coordinates `(x, y, z)` into a **78-dimensional translation- and scale-invariant geometric feature vector** (wrist-normalized coordinates, fingertip-to-wrist distances, finger flexion angles, and inter-finger spread ratios). It trains multiple scikit-learn classifiers on the fly and exposes an interactive Streamlit studio for real-time recognition, custom finger articulation testing, and sentence construction.

## Key Features

- **Geometric Feature Engineering:** Normalizes hand landmarks relative to wrist origin and palm scale while extracting finger flexion cosines and fingertip spread distances.
- **Multi-Model ML Pipeline:** Switch between Random Forest, Extra Trees, RBF Support Vector Machine, and Multi-Layer Perceptron classifiers with live accuracy and confusion matrix diagnostics.
- **Interactive 21-Keypoint Landmark Studio:** Visualize the 21-joint hand skeleton in Plotly, simulate sensor noise, adjust individual finger curls, and build translated sentences token-by-token.
- **Webcam & Photo Inference:** Supports live webcam snapshots and image uploads via MediaPipe Hands landmark detection.
- **Zero-Setup Dataset Included:** Ships with a pre-generated 1,120-sample landmark dataset (`data/asl_hand_landmarks.csv`) and gesture metadata dictionary (`data/gesture_dictionary.json`) covering 14 ASL letters and common phrases.

## Tech Stack

- **Frontend / UI:** Streamlit, Plotly
- **Machine Learning:** scikit-learn, NumPy, Pandas
- **Computer Vision (Optional Live Capture):** MediaPipe Hands, OpenCV, Pillow

## Project Structure

```text
ai_sign_language_recognition/
├── app.py                        # Main Streamlit web application & UI
├── features.py                   # 78-feature geometric hand landmark extractor
├── model_pipeline.py             # ML training, evaluation & MediaPipe inference pipeline
├── requirements.txt              # Open-source Python dependencies
├── README.md                     # Project documentation
└── data/
    ├── asl_hand_landmarks.csv    # Ready-to-run 1,120-sample 3D landmark dataset
    └── gesture_dictionary.json   # Gesture descriptions and spoken text mappings
```

## Setup & Run Instructions

1. **Extract the archive and navigate into the project folder:**
   ```bash
   unzip ai_sign_language_recognition.zip
   cd ai_sign_language_recognition
   ```

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL shown in your terminal (typically `http://localhost:8501`) in your browser.
