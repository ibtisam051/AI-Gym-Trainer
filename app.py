import mimetypes
import os
from collections import Counter
from flask import Flask, render_template, Response, request, redirect, url_for
from werkzeug.utils import secure_filename
import cv2

import camera
from camera import Video
from exercise_model import load_exercise_model, load_model_metrics, predict_exercise, get_friendly_name

app = Flask(__name__)
app.secret_key = 'ai-trainer-secret-key'  # Required for session management

# Ensure upload folder exists
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def init_pose_landmarker(model_path=camera.MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    options = camera.mp.tasks.vision.PoseLandmarkerOptions(
        base_options=camera.mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=camera.mp.tasks.vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return camera.mp.tasks.vision.PoseLandmarker.create_from_options(options)


def predict_exercise_from_video(video_path, model_bundle, max_frames=40, frame_skip=8):
    if model_bundle is None:
        return None

    try:
        landmarker = init_pose_landmarker()
    except Exception as e:
        print(f"Exercise classifier error: {e}")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        landmarker.close()
        return None

    counts = Counter()
    frame_index = 0
    processed_frames = 0

    while processed_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_skip != 0:
            frame_index += 1
            continue

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = camera.mp.Image(image_format=camera.mp.ImageFormat.SRGB, data=image_rgb)

        try:
            detection_result = landmarker.detect_for_video(mp_image, frame_index)
        except Exception as e:
            print(f"Pose detection failed during classification: {e}")
            frame_index += 1
            continue

        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            predicted = predict_exercise(detection_result.pose_landmarks[0], model_bundle)
            if predicted is not None:
                counts[predicted] += 1

        frame_index += 1
        processed_frames += 1

    cap.release()
    landmarker.close()

    if not counts:
        return None

    return counts.most_common(1)[0][0]


@app.route('/')
def index():
    return render_template(
        'index.html',
        current_exercise=camera.current_exercise,
        current_count=camera.exercise_counters[camera.current_exercise]['count'],
        model_metrics=load_model_metrics()
    )


def gen(camera):
    while True:
        frame = camera.get_frame()

        # ✅ Handle video end or errors
        if frame is None:
            break

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')


# ✅ Webcam OR video file via URL param
@app.route('/video')
def video():
    video_path = request.args.get('file')

    if video_path:
        return Response(gen(Video(video_path)),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    else:
        return Response(gen(Video(0)),
                        mimetype='multipart/x-mixed-replace; boundary=frame')


# ✅ Upload video file
@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')

    if file and file.filename != "":
        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        return Response(gen(Video(path)),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

    return "No file uploaded"


@app.route('/classify', methods=['GET', 'POST'])
def classify():
    prediction = None
    error = None
    filename = None

    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename != "":
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            model_bundle = load_exercise_model()
            if model_bundle is None:
                error = "Exercise classifier model not found. Train the classifier before using this page."
            else:
                predicted = predict_exercise_from_video(path, model_bundle)
                if predicted:
                    prediction = get_friendly_name(predicted)
                else:
                    error = "Could not classify the uploaded video. Please upload a clear exercise video."
        else:
            error = "No file uploaded."

    return render_template('classify.html', prediction=prediction, error=error, filename=filename)


# ✅ Set exercise type
@app.route('/set_exercise', methods=['POST'])
def set_exercise():
    exercise = request.form.get('exercise')
    if exercise in ['bicep_curls', 'push_ups', 'squats', 'shoulder_press']:
        camera.current_exercise = exercise
    return redirect(url_for('index'))


# ✅ Reset exercise counter
@app.route('/reset', methods=['POST'])
def reset_counter():
    camera.exercise_counters[camera.current_exercise]['count'] = 0
    camera.exercise_counters[camera.current_exercise]['pos'] = None
    return redirect(url_for('index'))


if __name__ == "__main__":
    app.run(debug=True)