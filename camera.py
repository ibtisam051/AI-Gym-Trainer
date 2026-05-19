import cv2
import mediapipe as mp
import numpy as np
import os
import sys

from exercise_model import load_exercise_model, predict_exercise, get_friendly_name

# Configuration
MODEL_PATH = "pose_landmarker.task"
font = cv2.FONT_HERSHEY_SIMPLEX
light_green = (127, 233, 100)
blue = (255, 127, 0)
red = (50, 50, 255)
yellow = (0, 255, 255)

# Exercise states and counters
exercise_counters = {
    'bicep_curls': {'count': 0, 'pos': None, 'up_frames': 0, 'down_frames': 0, 'feedback': '', 'feedback_timer': 0},
    'push_ups': {'count': 0, 'pos': None, 'up_frames': 0, 'down_frames': 0, 'feedback': '', 'feedback_timer': 0},
    'squats': {'count': 0, 'pos': None, 'up_frames': 0, 'down_frames': 0, 'feedback': '', 'feedback_timer': 0},
    'shoulder_press': {'count': 0, 'pos': None, 'up_frames': 0, 'down_frames': 0, 'feedback': '', 'feedback_timer': 0}
}

# Form quality levels
FORM_GOOD = 'good'
FORM_PARTIAL = 'partial'
FORM_INCOMPLETE = 'incomplete'

current_exercise = 'bicep_curls'  # Default exercise

# PoseLandmark enum for easier access
PoseLandmark = {
    'NOSE': 0,
    'LEFT_EYE_INNER': 1,
    'LEFT_EYE': 2,
    'LEFT_EYE_OUTER': 3,
    'RIGHT_EYE_INNER': 4,
    'RIGHT_EYE': 5,
    'RIGHT_EYE_OUTER': 6,
    'LEFT_EAR': 7,
    'RIGHT_EAR': 8,
    'MOUTH_LEFT': 9,
    'MOUTH_RIGHT': 10,
    'LEFT_SHOULDER': 11,
    'RIGHT_SHOULDER': 12,
    'LEFT_ELBOW': 13,
    'RIGHT_ELBOW': 14,
    'LEFT_WRIST': 15,
    'RIGHT_WRIST': 16,
    'LEFT_PINKY': 17,
    'RIGHT_PINKY': 18,
    'LEFT_INDEX': 19,
    'RIGHT_INDEX': 20,
    'LEFT_THUMB': 21,
    'RIGHT_THUMB': 22,
    'LEFT_HIP': 23,
    'RIGHT_HIP': 24,
    'LEFT_KNEE': 25,
    'RIGHT_KNEE': 26,
    'LEFT_ANKLE': 27,
    'RIGHT_ANKLE': 28,
    'LEFT_HEEL': 29,
    'RIGHT_HEEL': 30,
    'LEFT_FOOT_INDEX': 31,
    'RIGHT_FOOT_INDEX': 32
}

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return int(angle)

def calculate_distance(a, b):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

# Exercise-specific landmark sets and connections
EXERCISE_LANDMARKS = {
    'bicep_curls': [11, 12, 13, 14, 15, 16],  # Shoulders, elbows, wrists
    'push_ups': [11, 12, 13, 14, 15, 16, 23, 24],  # Arms and hips
    'squats': [23, 24, 25, 26, 27, 28],  # Hips, knees, ankles
    'shoulder_press': [11, 12, 13, 14, 15, 16, 23, 24]  # Arms and hips
}

EXERCISE_CONNECTIONS = {
    'bicep_curls': [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)],
    'push_ups': [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24), (11, 23), (12, 24)],
    'squats': [(23, 24), (23, 25), (24, 26), (25, 27), (26, 28)],
    'shoulder_press': [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24), (11, 23), (12, 24)]
}

# Full pose connections as fallback
POSE_CONNECTIONS = [
    (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 12), (23, 24), (11, 23), (12, 24),
    (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32),
    (5, 7), (7, 9), (6, 8), (8, 10)
]

def draw_pose_skeleton(frame, pose_landmarks, w, h, exercise):
    """Draw only exercise-relevant pose skeleton lines and keypoints."""
    connections = EXERCISE_CONNECTIONS.get(exercise, POSE_CONNECTIONS)
    landmarks = EXERCISE_LANDMARKS.get(exercise, list(range(len(pose_landmarks))))

    # Draw connections
    for start_idx, end_idx in connections:
        if start_idx in landmarks and end_idx in landmarks:
            start = pose_landmarks[start_idx]
            end = pose_landmarks[end_idx]
            x1, y1 = int(start.x * w), int(start.y * h)
            x2, y2 = int(end.x * w), int(end.y * h)
            if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
                cv2.line(frame, (x1, y1), (x2, y2), light_green, 2)

    # Draw keypoints
    for idx in landmarks:
        if idx < len(pose_landmarks):
            landmark = pose_landmarks[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (x, y), 4, blue, -1)


def detect_pose_orientation(landmarks, w):
    """Detect if pose is front-facing or side-facing based on shoulder distance."""
    l_shoulder_x = landmarks[PoseLandmark['LEFT_SHOULDER']].x * w
    r_shoulder_x = landmarks[PoseLandmark['RIGHT_SHOULDER']].x * w
    shoulder_distance = abs(l_shoulder_x - r_shoulder_x)
    # If shoulders are far apart (>100 pixels), likely front view; else side view
    return 'front' if shoulder_distance > 100 else 'side'


def draw_text_box(frame, text, origin, font_scale=0.8, thickness=2, bg_color=(0, 0, 0), text_color=(255, 255, 255), padding=10):
    """Draw a solid background box with text for readability."""
    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    x1 = x
    y1 = y - text_size[1] - padding
    x2 = x + text_size[0] + padding * 2
    y2 = y + padding // 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(frame, text, (x + padding, y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def set_form_feedback(exercise_name, feedback_text, timer_frames=20):
    """Set form feedback message with display timer."""
    exercise_counters[exercise_name]['feedback'] = feedback_text
    exercise_counters[exercise_name]['feedback_timer'] = timer_frames

def display_form_feedback(frame, exercise_name):
    """Display form feedback on the video frame."""
    state = exercise_counters[exercise_name]
    if state['feedback'] and state['feedback_timer'] > 0:
        feedback = state['feedback']
        # Color based on feedback type
        if 'Good' in feedback or 'Perfect' in feedback or 'Great' in feedback:
            color = light_green
        elif 'Range' in feedback or 'Incomplete' in feedback or 'Go lower' in feedback or 'Go deeper' in feedback:
            color = yellow
        else:
            color = red

        draw_text_box(frame, feedback, (20, 180), font_scale=1.0, thickness=2, bg_color=(0, 0, 0), text_color=color, padding=14)
        state['feedback_timer'] -= 1
    else:
        state['feedback'] = ''
        state['feedback_timer'] = 0


def detect_exercise_selection(landmarks, w, h):
    """Detect exercise selection based on right index finger position"""
    global current_exercise

    r_index_x = landmarks[PoseLandmark['RIGHT_INDEX']].x * w
    r_index_y = landmarks[PoseLandmark['RIGHT_INDEX']].y * h

    # Selection zones (top of screen)
    if r_index_y < 40:  # Top 40 pixels
        if 510 < r_index_x < 640:  # Right side
            current_exercise = 'push_ups'
        elif 380 < r_index_x < 510:  # Middle right
            current_exercise = 'bicep_curls'
        elif 250 < r_index_x < 380:  # Middle left
            current_exercise = 'squats'
        elif 120 < r_index_x < 250:  # Left
            current_exercise = 'shoulder_press'


def update_exercise_state(exercise_name, is_up, is_down, stable_threshold=3):
    """Use frame stability to reduce jitter and count only real reps."""
    state = exercise_counters[exercise_name]

    if is_up:
        state['up_frames'] += 1
        state['down_frames'] = 0
    elif is_down:
        state['down_frames'] += 1
        state['up_frames'] = 0
    else:
        state['up_frames'] = 0
        state['down_frames'] = 0

    if state['up_frames'] >= stable_threshold:
        state['pos'] = 'up'

    if state['down_frames'] >= stable_threshold and state['pos'] == 'up':
        state['pos'] = 'down'
        state['count'] += 1


def check_bicep_curls(landmarks, w, h, frame, orientation):
    """Detect bicep curls using both arms, adaptive to front/side view."""
    global exercise_counters

    # Get landmarks for both arms
    l_shoulder = [landmarks[PoseLandmark['LEFT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['LEFT_SHOULDER']].y * h]
    l_elbow = [landmarks[PoseLandmark['LEFT_ELBOW']].x * w,
               landmarks[PoseLandmark['LEFT_ELBOW']].y * h]
    l_wrist = [landmarks[PoseLandmark['LEFT_WRIST']].x * w,
               landmarks[PoseLandmark['LEFT_WRIST']].y * h]

    r_shoulder = [landmarks[PoseLandmark['RIGHT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['RIGHT_SHOULDER']].y * h]
    r_elbow = [landmarks[PoseLandmark['RIGHT_ELBOW']].x * w,
               landmarks[PoseLandmark['RIGHT_ELBOW']].y * h]
    r_wrist = [landmarks[PoseLandmark['RIGHT_WRIST']].x * w,
               landmarks[PoseLandmark['RIGHT_WRIST']].y * h]

    if orientation == 'front':
        # Front view: use elbow angles
        left_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
        right_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

        # Display angles (smaller, less intrusive)
        cv2.putText(frame, f"L:{left_angle}", tuple(np.array(l_elbow).astype(int)),
                    font, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"R:{right_angle}", tuple(np.array(r_elbow).astype(int)),
                    font, 0.4, (200, 200, 200), 1)

        # Form feedback
        if left_angle >= 165 and right_angle >= 165:
            up = True
            if exercise_counters['bicep_curls']['pos'] != 'up':
                set_form_feedback('bicep_curls', 'Arms extended!')
        else:
            up = False
            
        if left_angle <= 70 and right_angle <= 70:
            down = True
            if exercise_counters['bicep_curls']['pos'] == 'up':
                set_form_feedback('bicep_curls', 'Perfect form!')
        elif (left_angle > 100 or right_angle > 100) and exercise_counters['bicep_curls']['pos'] == 'up':
            down = False
            set_form_feedback('bicep_curls', 'Full range needed!')
        else:
            down = False
    else:
        # Side view: use vertical wrist position relative to shoulder
        l_up = l_wrist[1] < l_shoulder[1]
        l_down = l_wrist[1] > l_shoulder[1]
        r_up = r_wrist[1] < r_shoulder[1]
        r_down = r_wrist[1] > r_shoulder[1]

        up = l_up or r_up
        down = l_down or r_down
        
        if up:
            if exercise_counters['bicep_curls']['pos'] != 'up':
                set_form_feedback('bicep_curls', 'Lift up!')
        if down and exercise_counters['bicep_curls']['pos'] == 'up':
            set_form_feedback('bicep_curls', 'Great form!')

    update_exercise_state('bicep_curls', up, down)


def check_push_ups(landmarks, w, h, frame, orientation):
    """Detect push-ups using arm angles, adaptive to view."""
    global exercise_counters

    # Get landmarks
    l_shoulder = [landmarks[PoseLandmark['LEFT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['LEFT_SHOULDER']].y * h]
    l_elbow = [landmarks[PoseLandmark['LEFT_ELBOW']].x * w,
               landmarks[PoseLandmark['LEFT_ELBOW']].y * h]
    l_wrist = [landmarks[PoseLandmark['LEFT_WRIST']].x * w,
               landmarks[PoseLandmark['LEFT_WRIST']].y * h]

    r_shoulder = [landmarks[PoseLandmark['RIGHT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['RIGHT_SHOULDER']].y * h]
    r_elbow = [landmarks[PoseLandmark['RIGHT_ELBOW']].x * w,
               landmarks[PoseLandmark['RIGHT_ELBOW']].y * h]
    r_wrist = [landmarks[PoseLandmark['RIGHT_WRIST']].x * w,
               landmarks[PoseLandmark['RIGHT_WRIST']].y * h]

    # Calculate angles
    left_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
    right_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)

    # Display angles (smaller)
    cv2.putText(frame, f"L:{left_angle}", tuple(np.array(l_elbow).astype(int)),
                font, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, f"R:{right_angle}", tuple(np.array(r_elbow).astype(int)),
                font, 0.4, (200, 200, 200), 1)

    if orientation == 'front':
        if left_angle >= 165 and right_angle >= 165:
            up = True
            if exercise_counters['push_ups']['pos'] != 'up':
                set_form_feedback('push_ups', 'Up position!')
        else:
            up = False
            
        if left_angle <= 95 and right_angle <= 95:
            down = True
            if exercise_counters['push_ups']['pos'] == 'up':
                set_form_feedback('push_ups', 'Perfect form!')
        elif (left_angle > 120 or right_angle > 120) and exercise_counters['push_ups']['pos'] == 'up':
            down = False
            set_form_feedback('push_ups', 'Go lower!')
        else:
            down = False
    else:
        # Side view: more lenient
        up = left_angle >= 165 or right_angle >= 165
        down = left_angle <= 95 or right_angle <= 95
        
        if up and exercise_counters['push_ups']['pos'] != 'up':
            set_form_feedback('push_ups', 'Up position!')
        if down and exercise_counters['push_ups']['pos'] == 'up':
            set_form_feedback('push_ups', 'Great form!')

    update_exercise_state('push_ups', up, down)

def check_squats(landmarks, w, h, frame, orientation):
    """Detect squats using knee angles and hip position"""
    global exercise_counters

    # Get landmarks for legs
    l_hip = [landmarks[PoseLandmark['LEFT_HIP']].x * w,
             landmarks[PoseLandmark['LEFT_HIP']].y * h]
    l_knee = [landmarks[PoseLandmark['LEFT_KNEE']].x * w,
              landmarks[PoseLandmark['LEFT_KNEE']].y * h]
    l_ankle = [landmarks[PoseLandmark['LEFT_ANKLE']].x * w,
               landmarks[PoseLandmark['LEFT_ANKLE']].y * h]

    r_hip = [landmarks[PoseLandmark['RIGHT_HIP']].x * w,
             landmarks[PoseLandmark['RIGHT_HIP']].y * h]
    r_knee = [landmarks[PoseLandmark['RIGHT_KNEE']].x * w,
              landmarks[PoseLandmark['RIGHT_KNEE']].y * h]
    r_ankle = [landmarks[PoseLandmark['RIGHT_ANKLE']].x * w,
               landmarks[PoseLandmark['RIGHT_ANKLE']].y * h]

    # Calculate knee angles
    left_knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
    right_knee_angle = calculate_angle(r_hip, r_knee, r_ankle)

    # Display angles (smaller)
    cv2.putText(frame, f"LK:{left_knee_angle}", tuple(np.array(l_knee).astype(int)),
                font, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, f"RK:{right_knee_angle}", tuple(np.array(r_knee).astype(int)),
                font, 0.4, (200, 200, 200), 1)

    if orientation == 'front':
        if left_knee_angle >= 165 and right_knee_angle >= 165:
            up = True
            if exercise_counters['squats']['pos'] != 'up':
                set_form_feedback('squats', 'Stand up!')
        else:
            up = False
            
        if left_knee_angle <= 100 and right_knee_angle <= 100:
            down = True
            if exercise_counters['squats']['pos'] == 'up':
                set_form_feedback('squats', 'Excellent squat!')
        elif (left_knee_angle > 130 or right_knee_angle > 130) and exercise_counters['squats']['pos'] == 'up':
            down = False
            set_form_feedback('squats', 'Go deeper!')
        else:
            down = False
    else:
        up = left_knee_angle >= 165 or right_knee_angle >= 165
        down = left_knee_angle <= 100 or right_knee_angle <= 100
        
        if up and exercise_counters['squats']['pos'] != 'up':
            set_form_feedback('squats', 'Stand up!')
        if down and exercise_counters['squats']['pos'] == 'up':
            set_form_feedback('squats', 'Good form!')

    update_exercise_state('squats', up, down)

def check_shoulder_press(landmarks, w, h, frame, orientation):
    """Detect shoulder press using arm angles from shoulders"""
    global exercise_counters

    # Get landmarks
    l_shoulder = [landmarks[PoseLandmark['LEFT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['LEFT_SHOULDER']].y * h]
    l_elbow = [landmarks[PoseLandmark['LEFT_ELBOW']].x * w,
               landmarks[PoseLandmark['LEFT_ELBOW']].y * h]
    l_wrist = [landmarks[PoseLandmark['LEFT_WRIST']].x * w,
               landmarks[PoseLandmark['LEFT_WRIST']].y * h]

    r_shoulder = [landmarks[PoseLandmark['RIGHT_SHOULDER']].x * w,
                  landmarks[PoseLandmark['RIGHT_SHOULDER']].y * h]
    r_elbow = [landmarks[PoseLandmark['RIGHT_ELBOW']].x * w,
               landmarks[PoseLandmark['RIGHT_ELBOW']].y * h]
    r_wrist = [landmarks[PoseLandmark['RIGHT_WRIST']].x * w,
               landmarks[PoseLandmark['RIGHT_WRIST']].y * h]

    # Get hip positions for reference
    l_hip = [landmarks[PoseLandmark['LEFT_HIP']].x * w,
             landmarks[PoseLandmark['LEFT_HIP']].y * h]
    r_hip = [landmarks[PoseLandmark['RIGHT_HIP']].x * w,
             landmarks[PoseLandmark['RIGHT_HIP']].y * h]

    # Calculate angles from hips to wrists via shoulders
    left_shoulder_angle = calculate_angle(l_hip, l_shoulder, l_wrist)
    right_shoulder_angle = calculate_angle(r_hip, r_shoulder, r_wrist)

    # Display angles (smaller)
    cv2.putText(frame, f"LS:{left_shoulder_angle}", tuple(np.array(l_shoulder).astype(int)),
                font, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, f"RS:{right_shoulder_angle}", tuple(np.array(r_shoulder).astype(int)),
                font, 0.4, (200, 200, 200), 1)

    if orientation == 'front':
        # Front view: use shoulder angles
        if left_shoulder_angle >= 160 and right_shoulder_angle >= 160:
            up = True
            if exercise_counters['shoulder_press']['pos'] != 'up':
                set_form_feedback('shoulder_press', 'Press up!')
        else:
            up = False
            
        if left_shoulder_angle <= 80 and right_shoulder_angle <= 80:
            down = True
            if exercise_counters['shoulder_press']['pos'] == 'up':
                set_form_feedback('shoulder_press', 'Perfect press!')
        elif (left_shoulder_angle > 110 or right_shoulder_angle > 110) and exercise_counters['shoulder_press']['pos'] == 'up':
            down = False
            set_form_feedback('shoulder_press', 'Press overhead!')
        else:
            down = False
    else:
        # Side view: use wrist vertical position relative to shoulder
        l_up = l_wrist[1] < l_shoulder[1]
        l_down = l_wrist[1] > l_shoulder[1]
        r_up = r_wrist[1] < r_shoulder[1]
        r_down = r_wrist[1] > r_shoulder[1]

        up = l_up or r_up
        down = l_down or r_down
        
        if up and exercise_counters['shoulder_press']['pos'] != 'up':
            set_form_feedback('shoulder_press', 'Press up!')
        if down and exercise_counters['shoulder_press']['pos'] == 'up':
            set_form_feedback('shoulder_press', 'Good form!')

    update_exercise_state('shoulder_press', up, down)


class Video(object):
    def __init__(self, source=0):
        self.video = cv2.VideoCapture(source)
        self.landmarker = None
        self.model_bundle = load_exercise_model()
        self.frame_count = 0
        self.use_fallback = False
        
        # Try to initialize pose landmarker with new API
        if os.path.exists(MODEL_PATH):
            try:
                print("Initializing MediaPipe Pose Landmarker...")
                
                options = mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
                print("✓ Pose Landmarker initialized successfully")
            except Exception as e:
                print(f"⚠ Error initializing Pose Landmarker: {e}")
                print("⚠ Please ensure pose_landmarker.task exists in the current directory")
                self.use_fallback = True
        else:
            print(f"⚠ Model file not found: {MODEL_PATH}")
            print("⚠ To fix this:")
            print("  1. Run: python download_model.py")
            print("  2. Or manually download the model from:")
            print("     https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker")
            print("  3. Place it in:", os.path.abspath(MODEL_PATH))
            self.use_fallback = True

    def __del__(self):
        self.video.release()
        if self.landmarker:
            try:
                self.landmarker.close()
            except:
                pass

    def get_frame(self):
        global current_exercise, exercise_counters

        ret, frame = self.video.read()

        if not ret:
            if not self.video.isOpened():
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Camera not available", (30, 240),
                           font, 1, (0, 0, 255), 2)
                ret, jpg = cv2.imencode('.jpg', frame)
                return jpg.tobytes() if ret else None
            return None

        frame = cv2.resize(frame, (640, 480))
        h, w = frame.shape[:2]

        try:
            if self.use_fallback or not self.landmarker:
                # Fallback: Simple pose drawing with basic landmarks
                cv2.putText(frame, "Model needed - check console for instructions",
                           (50, 50), font, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Exercise: {current_exercise.replace('_', ' ').title()}",
                           (50, 80), font, 0.7, light_green, 2)
                cv2.putText(frame, f"Reps: {exercise_counters[current_exercise]['count']}",
                           (50, 110), font, 1, light_green, 2)
            else:
                # Use new MediaPipe API
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=image_rgb
                )

                detection_result = self.landmarker.detect_for_video(mp_image, self.frame_count)
                self.frame_count += 1

                if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                    landmarks = detection_result.pose_landmarks[0]

                    # Detect pose orientation
                    orientation = detect_pose_orientation(landmarks, w)
                    cv2.putText(frame, f"View: {orientation.title()}", (10, 90), font, 0.6, yellow, 2)

                    # Deferred ML-based exercise prediction
                    if self.model_bundle is not None:
                        try:
                            predicted = predict_exercise(landmarks, self.model_bundle)
                            predicted_text = get_friendly_name(predicted)
                            draw_text_box(frame, f"Predicted: {predicted_text}", (10, 125), font_scale=0.6, thickness=2, bg_color=(10, 10, 10), text_color=light_green)
                        except Exception:
                            predicted = None

                    # Detect exercise selection
                    detect_exercise_selection(landmarks, w, h)

                    # Perform exercise-specific detection
                    if current_exercise == 'bicep_curls':
                        check_bicep_curls(landmarks, w, h, frame, orientation)
                    elif current_exercise == 'push_ups':
                        check_push_ups(landmarks, w, h, frame, orientation)
                    elif current_exercise == 'squats':
                        check_squats(landmarks, w, h, frame, orientation)
                    elif current_exercise == 'shoulder_press':
                        check_shoulder_press(landmarks, w, h, frame, orientation)

                # Show current exercise and rep count with background boxes
                draw_text_box(frame, f"Exercise: {current_exercise.replace('_', ' ').title()}", (10, 35), font_scale=0.6, thickness=2)
                draw_text_box(frame, f"Reps: {exercise_counters[current_exercise]['count']}", (10, 70), font_scale=0.8, thickness=2, bg_color=(20, 20, 20), text_color=light_green)

                # Display form feedback
                display_form_feedback(frame, current_exercise)

                # Draw pose skeleton and landmarks
                if detection_result.pose_landmarks:
                    for pose_landmarks in detection_result.pose_landmarks:
                        draw_pose_skeleton(frame, pose_landmarks, w, h, current_exercise)


        except Exception as e:
            print(f"Error in pose detection: {e}")
            cv2.putText(frame, f"Error: {str(e)[:40]}", (50, 50),
                       font, 0.5, (0, 0, 255), 1)

        ret, jpg = cv2.imencode('.jpg', frame)
        return jpg.tobytes() if ret else None

    def draw_exercise_ui(self, frame):
        """Draw the exercise selection interface"""
        # Draw selection zones at the top
        zones = [
            ("Push-ups", 510, 640, blue),
            ("Curls", 380, 510, blue),
            ("Squats", 250, 380, blue),
            ("Shoulder Press", 120, 250, blue)
        ]

        for exercise_name, x1, x2, color in zones:
            cv2.rectangle(frame, (x1, 0), (x2, 40), color, 2)
            cv2.putText(frame, exercise_name, (x1 + 10, 30), font, 0.6, light_green, 2)

        # Highlight current exercise
        current_zones = {
            'push_ups': (510, 640),
            'bicep_curls': (380, 510),
            'squats': (250, 380),
            'shoulder_press': (120, 250)
        }

        if current_exercise in current_zones:
            x1, x2 = current_zones[current_exercise]
            cv2.rectangle(frame, (x1, 0), (x2, 40), yellow, 3)


# Make variables accessible to other modules
__all__ = ['Video', 'current_exercise', 'exercise_counters']
