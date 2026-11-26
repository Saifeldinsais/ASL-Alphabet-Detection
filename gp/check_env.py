"""Check that the environment is ready: libraries, MediaPipe model, and webcam.

Run:  .venv/bin/python check_env.py
"""
import importlib
import sys
from pathlib import Path

MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"
ok = True

print(f"Python {sys.version.split()[0]}")
for name in ["mediapipe", "cv2", "numpy", "pandas", "sklearn", "imblearn", "matplotlib", "seaborn", "scipy", "joblib"]:
    try:
        mod = importlib.import_module(name)
        print(f"  [ok] {name} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] {name}: {e}")

try:
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=1))
    detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((64, 64, 3), np.uint8)))
    print(f"  [ok] MediaPipe hand landmark model loads ({MODEL.name})")
except Exception as e:
    ok = False
    print(f"  [FAIL] MediaPipe model: {e}")

try:
    import cv2

    cap = cv2.VideoCapture(0)
    got, frame = cap.read()
    cap.release()
    if got:
        print(f"  [ok] webcam works ({frame.shape[1]}x{frame.shape[0]})")
    else:
        print("  [warn] webcam not readable. On macOS, allow camera access for your terminal app in "
              "System Settings > Privacy & Security > Camera")
except Exception as e:
    print(f"  [warn] webcam check failed: {e}")

print("\nEnvironment ready!" if ok else "\nSome checks failed, see above.")
