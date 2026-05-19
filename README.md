# AI-Gym-Trainer

## Features

- **Multiple Exercise Support**: Bicep Curls, Push-ups, Squats, and Shoulder Press
- **Real-time Pose Detection**: Uses MediaPipe for accurate body pose tracking
- **Precise Rep Counting**: Advanced angle-based detection with customizable thresholds
- **Interactive UI**: Web-based interface with exercise selection buttons
- **Video Upload Support**: Process pre-recorded workout videos
- **Live Webcam Feed**: Real-time exercise tracking via webcam

## Supported Exercises

### 1. Bicep Curls
- Tracks both arms simultaneously
- Detects full range of motion (extended to contracted)
- Angle thresholds: 160° (up) to 50° (down)

### 2. Push-ups
- Monitors arm bend during push-up motion
- More aggressive angle detection than curls
- Angle thresholds: 160° (up) to 90° (down)

### 3. Squats
- Tracks knee joint angles
- Monitors both legs for proper form
- Angle thresholds: 160° (standing) to 90° (squatted)

### 4. Shoulder Press
- Detects overhead arm movement
- Uses shoulder-to-hip angle calculations
- Angle thresholds: 150° (overhead) to 60° (resting)

## How to Use

1. **Select Exercise**: Click one of the exercise buttons on the web interface
2. **Start Webcam**: Click "Start Webcam" to begin live tracking
3. **Perform Exercise**: The system will count reps automatically
4. **Reset Counter**: Use the reset button to start over

## Demo:
This Demo is only the simulation of What does this system actually do. The Actual system is integrated with Webapp using Flask as a backend

https://user-images.githubusercontent.com/80248743/197274756-8ef45a55-b1b8-49c9-8287-5b394ab0d8ef.mov

## Future AI Improvements

- Add a small classifier on top of MediaPipe landmarks to improve rep recognition and exercise phase detection.
- Use a dataset of labeled exercise videos or pose sequences to train a model that distinguishes exercise types and repetition states.
- Common datasets: custom gym exercise recordings, COCO keypoints, Kinetics-400, or MPII combined with self-collected workout sequences.
- Use features like joint angles, limb distances, and pose velocities as input to a simple ML model (XGBoost, random forest, or small dense network).
- For stronger accuracy, use a temporal model (LSTM / 1D CNN) over sequential pose landmarks to reduce jitter and miscounts.
- If you want a more advanced solution, capture 30–60 seconds of labeled reps for each exercise and train on the landmark sequences rather than raw video pixels.

