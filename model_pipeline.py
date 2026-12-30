"""
model_pipeline.py
Handles scikit-learn model training, cross-validation metrics, inference,
and optional MediaPipe / OpenCV hand landmark extraction from uploaded images or webcam frames.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from features import extract_landmark_features, transform_dataframe

# Optional MediaPipe support for real-time webcam / photo landmark detection
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    OPENCV_AVAILABLE = False


MODEL_REGISTRY = {
    "Random Forest (Recommended)": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
    ),
    "Extra Trees Classifier": lambda: ExtraTreesClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "Support Vector Machine (RBF)": lambda: SVC(
        C=3.0, kernel="rbf", probability=True, random_state=42
    ),
    "Multi-Layer Perceptron (Neural Net)": lambda: MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=400, random_state=42
    ),
}


def load_dataset(data_dir: str = "data"):
    """Loads landmark CSV and gesture metadata dictionary."""
    csv_path = os.path.join(data_dir, "asl_hand_landmarks.csv")
    meta_path = os.path.join(data_dir, "gesture_dictionary.json")

    df = pd.read_csv(csv_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return df, metadata


def train_sign_classifier(df: pd.DataFrame, model_name: str = "Random Forest (Recommended)", test_size: float = 0.2):
    """
    Extracts geometric features, splits train/test sets, fits a scikit-learn pipeline,
    and returns the trained model alongside evaluation metrics.
    """
    X = transform_dataframe(df)
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    clf = MODEL_REGISTRY[model_name]()
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.classes_)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classes": classes,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes),
    }
    return pipeline, metrics


def predict_from_landmarks(pipeline, landmarks: np.ndarray):
    """Runs inference on a single (21, 3) landmark array and returns top predictions."""
    feat = extract_landmark_features(landmarks).reshape(1, -1)
    probs = pipeline.predict_proba(feat)[0]
    classes = pipeline.classes_
    ranked_idx = np.argsort(probs)[::-1]
    results = [
        {"label": str(classes[i]), "confidence": float(probs[i])}
        for i in ranked_idx
    ]
    return results


def detect_landmarks_from_image(image_rgb: np.ndarray):
    """
    Extracts 21 3D hand landmarks from an RGB image using MediaPipe Hands (if installed).
    Returns (landmarks_array, status_message).
    """
    if not MEDIAPIPE_AVAILABLE:
        return None, "MediaPipe is not installed in this environment. Install `mediapipe` and `opencv-python` for live camera extraction, or use the Interactive Landmark Studio."

    # Support both MediaPipe legacy solutions API and Tasks API gracefully
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        with mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5,
        ) as hands:
            res = hands.process(image_rgb)
            if not res.multi_hand_landmarks:
                return None, "No hand detected in the image. Ensure your hand is clearly visible against a plain background."
            hand_lms = res.multi_hand_landmarks[0]
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float64)
            return coords, "Hand landmarks detected successfully."

    return None, "Installed MediaPipe version requires a `.task` model bundle. Use the Landmark Simulator tab or install `mediapipe<=0.10.21` for zero-config webcam detection."
