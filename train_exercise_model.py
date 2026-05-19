import argparse
import json
import os
from pathlib import Path
import pickle
import time

import cv2
import mediapipe as mp
import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

from exercise_model import DATASET_LABELS, FEATURE_DIM, MODEL_DIR, MODEL_FILE, METRICS_FILE


def parse_args():
    parser = argparse.ArgumentParser(description="Train exercise classifier from pose landmarks.")
    parser.add_argument("--dataset-dir", default="dataset", help="Path to the root dataset folder")
    parser.add_argument("--frameskip", type=int, default=8, help="Sample every Nth frame from each video")
    parser.add_argument("--test-size", type=float, default=0.20, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


def init_pose_landmarker(model_path="pose_landmarker.task"):
    if not Path(model_path).exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def extract_landmark_features(landmarks):
    coords = []
    for lm in landmarks:
        coords.append(lm.x)
        coords.append(lm.y)

    arr = np.array(coords, dtype=np.float32).reshape(-1, 2)
    lhip = arr[23]
    rhip = arr[24]
    center = (lhip + rhip) / 2.0
    torso_width = max(abs(lhip[0] - rhip[0]), 1e-3)
    normalized = (arr - center) / torso_width
    return normalized.flatten()


def extract_samples_from_video(video_path, landmarker, frame_skip=8):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return []

    samples = []
    frame_index = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    timestamp_ms = 0
    video_frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_skip != 0:
            frame_index += 1
            continue

        timestamp_ms = int(round(frame_index * 1000.0 / fps))
        frame_index += 1
        frame = cv2.resize(frame, (640, 480))
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        try:
            detection_result = landmarker.detect(mp_image)
        except Exception as error:
            print(f"Pose detection failed on frame {frame_index} in {video_path}: {error}")
            continue
        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            sample = extract_landmark_features(landmarks)
            if sample.shape[0] == FEATURE_DIM:
                samples.append(sample)

    cap.release()
    return samples


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError("Dataset directory not found: %s" % dataset_dir)

    exercises = ["push-up", "squat", "shoulder press"]
    X = []
    y = []

    print("Initializing MediaPipe pose landmarker...")
    landmarker = init_pose_landmarker()

    for exercise in exercises:
        folder = dataset_dir / exercise
        if not folder.exists():
            print(f"Skipping missing folder: {folder}")
            continue

        videos = sorted([f for f in folder.iterdir() if f.suffix.lower() == ".mp4"])
        print(f"Processing {len(videos)} videos for exercise: {exercise}")
        start_time = time.time()
        for idx, video_path in enumerate(videos, start=1):
            samples = extract_samples_from_video(str(video_path), landmarker, frame_skip=args.frameskip)
            mapped_label = DATASET_LABELS[exercise]
            X.extend(samples)
            y.extend([mapped_label] * len(samples))
            if idx % 10 == 0:
                print(f"  processed {idx}/{len(videos)} videos, total frames={len(X)}")
        print(f"  finished {exercise} in {time.time() - start_time:.1f}s, extracted {len(y)} total samples so far")

    if len(X) == 0:
        raise RuntimeError("No training samples were extracted from the dataset.")

    X = np.stack(X, axis=0)
    y = np.array(y, dtype=object)

    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=150, random_state=args.random_state, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, zero_division=0)

    print("Training completed.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (macro): {precision:.4f}")
    print(f"Recall (macro): {recall:.4f}")
    print(f"F1-score (macro): {f1:.4f}")
    print("Classification report:\n", report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {"model": clf}
    dump(model_bundle, MODEL_FILE)

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "classes": sorted(list(set(y_test.tolist() + y_pred.tolist())))
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to {MODEL_FILE}")
    print(f"Saved metrics to {METRICS_FILE}")


if __name__ == "__main__":
    main()
