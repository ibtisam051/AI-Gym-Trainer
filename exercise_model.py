import json
import os
from pathlib import Path
import pickle
from typing import Dict, Optional

import numpy as np
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier

MODEL_DIR = Path("model")
MODEL_FILE = MODEL_DIR / "exercise_classifier.pkl"
METRICS_FILE = MODEL_DIR / "exercise_metrics.json"

DATASET_LABELS = {
    "push-up": "push_ups",
    "squat": "squats",
    "shoulder press": "shoulder_press"
}

POSE_LANDMARK_COUNT = 33
FEATURE_DIM = POSE_LANDMARK_COUNT * 2


def load_exercise_model():
    """Load the trained exercise classifier and return it if available."""
    if not MODEL_FILE.exists():
        return None

    try:
        model_bundle = load(MODEL_FILE)
        return model_bundle
    except Exception:
        return None


def load_model_metrics():
    """Load saved evaluation metrics for display in the web UI."""
    if not METRICS_FILE.exists():
        return None

    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def normalize_landmarks(landmarks):
    """Convert normalized pose landmarks to a centered feature vector."""
    if len(landmarks) != POSE_LANDMARK_COUNT:
        raise ValueError("Pose landmarks must have length 33")

    lhip = landmarks[23]
    rhip = landmarks[24]
    center_x = (lhip[0] + rhip[0]) / 2.0
    center_y = (lhip[1] + rhip[1]) / 2.0
    torso_width = max(abs(lhip[0] - rhip[0]), 1e-3)

    features = []
    for x, y in landmarks:
        features.append((x - center_x) / torso_width)
        features.append((y - center_y) / torso_width)

    return np.array(features, dtype=np.float32)


def landmarks_to_features(landmarks):
    """Convert a MediaPipe normalized landmark list to a feature vector."""
    coords = []
    for lm in landmarks:
        coords.append(lm.x)
        coords.append(lm.y)
    return normalize_landmarks(np.array(coords).reshape(-1, 2))


def predict_exercise(landmarks, model_bundle):
    """Predict the exercise label for the given landmarks."""
    if model_bundle is None:
        return None

    features = landmarks_to_features(landmarks).reshape(1, -1)
    prediction = model_bundle["model"].predict(features)
    return prediction[0]


def get_friendly_name(label: str) -> str:
    return label.replace("_", " ").title()
