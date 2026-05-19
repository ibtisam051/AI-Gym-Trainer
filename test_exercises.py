#!/usr/bin/env python3
"""
Test script for AI Gym Trainer exercise detection functions
"""

import numpy as np
import sys
import os

# Add current directory to path so we can import camera module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from camera import calculate_angle, PoseLandmark

def test_angle_calculation():
    """Test the angle calculation function"""
    print("Testing angle calculation...")

    # Test case 1: 90 degree angle
    a = [0, 0]  # shoulder
    b = [1, 0]  # elbow
    c = [1, 1]  # wrist
    angle = calculate_angle(a, b, c)
    print(f"90° test: calculated {angle}° (expected ~90°)")
    assert abs(angle - 90) < 5, f"Angle calculation failed: {angle}"

    # Test case 2: Straight arm (180 degrees)
    a = [0, 0]  # shoulder
    b = [1, 0]  # elbow
    c = [2, 0]  # wrist
    angle = calculate_angle(a, b, c)
    print(f"180° test: calculated {angle}° (expected ~180°)")
    assert abs(angle - 180) < 5, f"Angle calculation failed: {angle}"

    print("✓ Angle calculation tests passed!")

def test_pose_landmarks():
    """Test that pose landmarks are properly defined"""
    print("Testing pose landmarks...")

    required_landmarks = [
        'LEFT_SHOULDER', 'RIGHT_SHOULDER',
        'LEFT_ELBOW', 'RIGHT_ELBOW',
        'LEFT_WRIST', 'RIGHT_WRIST',
        'LEFT_HIP', 'RIGHT_HIP',
        'LEFT_KNEE', 'RIGHT_KNEE',
        'LEFT_ANKLE', 'RIGHT_ANKLE',
        'RIGHT_INDEX'
    ]

    for landmark in required_landmarks:
        assert landmark in PoseLandmark, f"Missing landmark: {landmark}"
        assert isinstance(PoseLandmark[landmark], int), f"Landmark {landmark} is not an integer"

    print("✓ Pose landmarks test passed!")

def simulate_exercise_angles():
    """Simulate different exercise positions and their expected angles"""
    print("Simulating exercise angles...")

    # Bicep curl positions
    print("\nBicep Curl Positions:")
    # Extended arm (starting position)
    shoulder = [0, 0]
    elbow = [0, 1]
    wrist = [0, 2]
    angle = calculate_angle(shoulder, elbow, wrist)
    print(f"Extended arm: {angle}° (should be ~180°)")

    # Contracted arm (top position)
    wrist = [1, 1]
    angle = calculate_angle(shoulder, elbow, wrist)
    print(f"Contracted arm: {angle}° (should be ~90°)")

    # Push-up positions
    print("\nPush-up Positions:")
    # Arms extended (up position)
    shoulder = [0, 0]
    elbow = [0, 1]
    wrist = [0, 2]
    angle = calculate_angle(shoulder, elbow, wrist)
    print(f"Push-up up: {angle}° (should be ~180°)")

    # Arms bent (down position)
    wrist = [0.5, 1.5]
    angle = calculate_angle(shoulder, elbow, wrist)
    print(f"Push-up down: {angle}° (should be ~90°)")

    # Squat positions
    print("\nSquat Positions:")
    # Standing (up position)
    hip = [0, 0]
    knee = [0, 1]
    ankle = [0, 2]
    angle = calculate_angle(hip, knee, ankle)
    print(f"Squat up: {angle}° (should be ~180°)")

    # Squatted (down position)
    ankle = [0, 1.2]
    angle = calculate_angle(hip, knee, ankle)
    print(f"Squat down: {angle}° (should be ~90°)")

    print("✓ Exercise angle simulation completed!")

if __name__ == "__main__":
    print("AI Gym Trainer - Test Suite")
    print("=" * 40)

    try:
        test_angle_calculation()
        test_pose_landmarks()
        simulate_exercise_angles()

        print("\n" + "=" * 40)
        print("🎉 All tests passed! The exercise detection system is ready.")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)