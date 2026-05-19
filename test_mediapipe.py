import mediapipe as mp
import urllib.request
import os

# Try different model URLs
urls = [
    "https://storage.googleapis.com/mediapipe-models/tasks/pose_landmarker/int8/1/pose_landmarker_oss.tflite",
    "https://storage.googleapis.com/download.tensorflow.org/models/mediapipe/pose_landmarker.tflite",
]

model_path = "pose_landmarker.tflite"

for url in urls:
    if not os.path.exists(model_path):
        print(f"Trying to download from {url}...")
        try:
            urllib.request.urlretrieve(url, model_path, lambda x, y, z: None)
            print(f"Successfully downloaded model")
            break
        except Exception as e:
            print(f"Failed: {e}")
    else:
        print(f"Model already exists")
        break

if os.path.exists(model_path):
    print(f"Using model at {model_path}")
else:
    print("Could not download model, will try with asset buffer")

# Try both direct file path and with proper directory
# Let's also check what files are in the current directory
print("\nFiles in current directory:")
print(os.listdir('.'))
