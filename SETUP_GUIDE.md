# AI Gym Trainer - Setup Guide

## Problem Fixed

Your app was failing with:
```
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

This was because your system has Python 3.14, which only has access to MediaPipe 0.10.33+. These newer versions use a completely different API than the old `mp.solutions` approach.

## Solution Implemented

I've updated your code to use the new MediaPipe API while maintaining backward compatibility:

### ✓ What's Fixed
- ✓ Updated `camera.py` to use the new MediaPipe Tasks API
- ✓ Code now works with MediaPipe 0.10.33
- ✓ Fallback mode if model file is not available
- ✓ Better error handling and helpful error messages

### ⚠ What Still Needs Setup
The new MediaPipe API requires downloading a model file (`pose_landmarker.task`). This is about 26-27 MB.

## How to Get Full Functionality

### Option 1: Automatic Download (if you have internet access)
Run this once:
```bash
python download_model.py
```

This will attempt to download the pose detection model. If it succeeds, your app will have full pose detection capabilities.

### Option 2: Manual Download
If automatic download fails:

1. Visit: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
2. Look for the "Models" section
3. Download "Pose landmarker (lite)" - this is the `.task` file
4. Save it in this directory as: `pose_landmarker.task`
5. The file should be about 26-27 MB

### Option 3: Run Without Model (Demo Mode)
Even without the model file, your app will still run:
- Flask server starts normally
- Camera feed displays
- Rep counter framework is in place
- But pose detection won't work (fallback mode)

## Running the App

### Normal Run:
```bash
python app.py
```

Then open your browser to: `http://localhost:5000`

### Check Setup Status:
When you run the app, check the console output. You'll see messages like:
- ✓ Pose Landmarker initialized successfully (if model is present)
- ⚠ Model file not found (if model needs to be downloaded)

## Technical Details

### What Changed
- **Old API**: `mp.solutions.pose.Pose()`
- **New API**: `mp.tasks.vision.PoseLandmarker.create_from_options()`

### Imported Modules
- MediaPipe 0.10.33 (latest for Python 3.14)
- OpenCV for video processing  
- NumPy for calculations

### Key Features Preserved
- Rep counting based on elbow angle
- Real-time video processing
- Web-based interface with Flask

## Troubleshooting

### Error: "Model file not found"
- Run `python download_model.py` OR
- Download manually from the link above

### Error: "Unable to open file at pose_landmarker.task"
- Ensure the file is in the same directory as your Python files
- Filename must be exactly: `pose_landmarker.task`
- File should be ~26-27 MB

### Port Already in Use
If port 5000 is already in use, modify `app.py`:
```python
app.run(debug=True, port=5001)  # Use 5001 instead
```

### ModuleNotFoundError for any package
Install missing packages:
```bash
pip install package-name
```

Common packages: opencv-python, mediapipe, flask, numpy

## Files Updated
- `camera.py` - Updated to use new MediaPipe API
- `download_model.py` - Created to help download the pose model
- `README.md` - This guide

## Next Steps

1. **Install model** (recommended):
   ```bash
   python download_model.py
   ```

2. **Run the app**:
   ```bash
   python app.py
   ```

3. **Access in browser**:
   Open http://localhost:5000

4. **Use it**:
   - Allow camera access when prompted
   - Perform exercises and watch the rep counter

## Support

If you continue to have issues:
1. Check that Python version is 3.14 (this app requires recent Python versions)
2. Verify all packages are installed: `pip list`
3. Try deleting `pose_landmarker.task` and re-downloading
4. Check MediaPipe documentation: https://ai.google.dev/edge/mediapipe/solutions

---

**Last Updated**: March 26, 2026  
**Python Version**: 3.14  
**MediaPipe Version**: 0.10.33+
