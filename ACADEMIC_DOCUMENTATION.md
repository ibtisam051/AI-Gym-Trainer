# AI Gym Trainer

## Abstract

AI Gym Trainer is a web-based exercise tracking system that combines real-time pose estimation with exercise recognition and repetition counting. It is implemented using Flask for the web backend, MediaPipe Pose Landmarker for skeletal landmark detection, and OpenCV for video frame processing. The system supports four exercises: bicep curls, push-ups, squats, and shoulder presses, and provides live form feedback and an interactive user interface.

## Introduction

Physical exercise monitoring is essential for safe and effective training, but many users lack access to personal trainers or fitness coaches. AI Gym Trainer addresses this gap by using computer vision to monitor body posture and count exercise repetitions in real time. The system operates through a browser interface and can process either webcam streams or uploaded workout videos.

## Objectives

- Provide accurate repetition counting for common gym exercises.
- Support both live webcam and uploaded video input.
- Offer immediate form feedback to improve exercise quality.
- Keep the user interface simple and intuitive.
- Use open-source pose estimation tools to avoid custom model training.

## System Architecture

The project consists of the following main components:

1. **Web Server (`app.py`)**
   - Flask application serving the HTML interface and video streaming endpoints.
   - Routes:
     - `/`: main page with exercise selection and controls.
     - `/video`: returns an MJPEG stream from webcam or uploaded video.
     - `/upload`: accepts uploaded video files and streams processed frames.
     - `/set_exercise`: updates the selected exercise.
     - `/reset`: resets the current exercise counter.

2. **Pose Processing (`camera.py`)**
   - Uses Google MediaPipe Pose Landmarker to detect 33 body landmarks.
   - Performs exercise-specific logic with angle calculations and temporal smoothing.
   - Draws a simplified skeleton for the current exercise and overlays feedback.

3. **User Interface (`templates/index.html`)**
   - Exercise selection buttons.
   - Webcam start/stop controls.
   - File upload support.
   - Visual rep counter, exercise display, and video feed area.

## Technical Stack

- **Python 3.x**: primary programming language
- **Flask**: web framework for routing and template rendering
- **OpenCV**: video capture, frame resizing, image encoding, and overlay rendering
- **MediaPipe**: pose landmark detection via the MediaPipe Pose Landmarker model
- **HTML/CSS/JavaScript**: frontend interface and webcam controls
- **Werkzeug**: secure file upload handling

## Methodology

### Pose Estimation

The system uses the MediaPipe Pose Landmarker model file (`pose_landmarker.task`) to detect pose landmarks in each frame. Landmarks include shoulders, elbows, wrists, hips, knees, and ankles.

### Angle Calculation

A custom `calculate_angle()` function computes joint angles using three landmark points. This function is the foundation for all exercise detection rules.

### Exercise Detection Logic

Each exercise uses a dedicated detector with its own set of relevant landmarks and thresholds:

- **Bicep Curls**
  - Uses shoulder-elbow-wrist angles.
  - Detects full arm extension and contraction.
  - Distinguishes front and side views.

- **Push-ups**
  - Uses arm angles and hip landmarks.
  - Detects top plank position and bottom chest-lowering position.

- **Squats**
  - Uses hip-knee-ankle angles.
  - Detects standing and squatted positions.

- **Shoulder Press**
  - Uses shoulder-hip-wrist angles.
  - Detects overhead press and rest positions.

### Stability Logic

A temporal smoothing mechanism prevents jitter and false counts:

- Each exercise maintains an `up_frames` and `down_frames` counter.
- A state transitions to `up` only after several consecutive frames meet the threshold.
- A rep is counted only after a stable `up` state followed by a stable `down` state.

## Innovation and Features

- **Adaptive exercise skeleton rendering**: only relevant joints and connections are drawn per exercise.
- **Front vs. side orientation detection**: the system alters detection thresholds based on pose orientation.
- **Form feedback messages**: live guidance appears on the video feed to encourage better technique.
- **Video upload and live webcam support**: users can choose the input source.
- **Simple but effective UI**: uses Flask templates and lightweight JavaScript for interaction.

## Evaluation and Accuracy

### Measurement Approach

This project is primarily heuristic-based. Accuracy is influenced by:

- quality of the webcam/video input
- lighting conditions
- user's distance from camera
- camera angle relative to the user
- correctness of MediaPipe landmark detection

### Expected Accuracy

Because the system relies on pose landmark estimates rather than a labeled dataset, its accuracy is approximate and scenario-dependent. Under good conditions (well-lit, clear frontal view, stable camera), the system can achieve reasonably reliable counting and form detection. However, it is not yet a rigorously validated research model.

Accuracy factors:

- **Front-facing view**: highest reliability for angle-based detection
- **Side-facing view**: improved tolerance with orientation-specific rules
- **Lighting and occlusion**: poor lighting or occluded joints reduce accuracy
- **Movement speed**: extremely fast motions may produce missed frames

### Current Limitation

- No formal quantitative accuracy evaluation has been completed.
- Feedback and detection are based on hand-crafted rules rather than learned classifiers.
- Results vary across users and environments.

## Implementation Details

### `app.py`

- `index()` renders `index.html` with the current exercise and rep count.
- `gen(camera)` streams JPEG-encoded frames for MJPEG video output.
- `video()` chooses between webcam and uploaded file input.
- `upload()` securely saves uploaded video files to the `uploads/` directory.
- `set_exercise()` stores the selected exercise in the `camera` module.
- `reset_counter()` clears the count and current position state.

### `camera.py`

- Initializes `VideoCapture` and MediaPipe Pose Landmarker.
- Implements fallback handling when the model or camera is unavailable.
- Draws pose landmarks and exercise skeletons on each frame.
- Provides function-specific trackers for each exercise.
- Uses `display_form_feedback()` to render readable guidance overlays.

### Frontend behavior

- `startWebcam()` sets the video feed source to `/video`.
- `stopWebcam()` clears the feed.
- Users can select one of four exercises via buttons.
- The UI displays the current exercise and rep count prominently.

## Results

The system demonstrates that a lightweight AI-assisted workout trainer can be built with minimal dependencies. It provides

- real-time exercise recognition,
- visual skeleton overlays,
- rep counting,
- form guidance,
- and a responsive browser interface.

This makes it suitable as a prototype for fitness training applications.

## Conclusion

AI Gym Trainer is a practical demonstration of how pose estimation can support home workout tracking. It combines an accessible Flask web application with MediaPipe-based pose analytics and custom exercise rules. While the system has limitations in accuracy and environment sensitivity, it provides a solid foundation for further research and extension.

## References

- Google MediaPipe Pose: https://developers.google.com/mediapipe
- Flask: https://flask.palletsprojects.com/
- OpenCV: https://opencv.org/
- Pose estimation literature and keypoint-based exercise detection methods
