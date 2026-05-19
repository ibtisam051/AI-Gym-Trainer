"""
Script to download the MediaPipe Pose Landmarker model.
This needs to be run once before running the app.
"""
import os
import urllib.request
import ssl
import json

# Model download options (try multiple URLs from different sources)
MODEL_URLS = [
    # Official MediaPipe storage
    "https://storage.googleapis.com/mediapipe-models/tasks/pose_landmarker/lite/latest/pose_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/tasks/pose_landmarker/lite/1/pose_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/tasks/pose_landmarker/full/latest/pose_landmarker.task",
    
    # GitHub raw content (if available)
    "https://raw.githubusercontent.com/google-ai-edge/mediapipe-models/main/tasks/pose_landmarker/lite/pose_landmarker.task",
    
    # Alternative: Try downloading as .tflite instead
    "https://storage.googleapis.com/mediapipe-models/tasks/pose_landmarker/lite/latest/pose_landmarker.tflite",
]

MODEL_PATH = "pose_landmarker.task"

def download_model():
    """Download the pose landmarker model."""
    if os.path.exists(MODEL_PATH):
        print(f"✓ Model already exists at {MODEL_PATH}")
        return True
    
    # Disable SSL verification for downloads
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except:
        pass
    
    for url in MODEL_URLS:
        try:
            print(f"\nAttempting: {url.split('/')[-1]}...")
            urllib.request.urlretrieve(url, MODEL_PATH, reporthook=_reporthook)
            print(f"\n✓ Successfully downloaded model to {MODEL_PATH}")
            return True
        except Exception as e:
            print(f"✗ Failed: {type(e).__name__}")
            continue
    
    print("\n" + "="*70)
    print("ERROR: Could not download model automatically.")
    print("="*70)
    print("\nManual Download Instructions:")
    print("-" * 70)
    print("1. Download the model from:")
    print("   https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker")
    print("\n2. Click the 'Download' button next to 'Pose landmarker (lite)' in the Models section")
    print("\n3. Save the file as 'pose_landmarker.task' in this directory:")
    print(f"   {os.path.abspath('.')}")
    print("\n" + "="*70)
    print("\nNote: The file should be named exactly 'pose_landmarker.task'")
    print("      The file size should be around 26-27 MB")
    print("="*70)
    return False

def _reporthook(block_num, block_size, total_size):
    """Progress hook for download."""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(downloaded * 100 // total_size, 100)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\rDownloading: {percent}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB)", end="")

if __name__ == "__main__":
    print("=" * 70)
    print("MediaPipe Pose Landmarker Model Downloader")
    print("=" * 70)
    success = download_model()
    if success:
        print("\n✓ Model is ready! You can now run: python app.py")
    else:
        print("\nAfter downloading the model manually, run this script again,")
        print("or directly run 'python app.py' to start the application.")

