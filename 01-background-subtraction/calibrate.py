"""
calibrate.py — Pixel-per-Meter Calibration Tool
================================================
Click two points on a frame that correspond to a known real-world distance
(e.g. a lane width of 3.7 m), and this script outputs your --ppm value.

Usage:
    python calibrate.py --video path/to/video.mp4 --real-distance 3.7

Instructions:
    1. The first frame of the video will appear.
    2. Click point 1, then point 2.
    3. The PPM value will be printed and shown on screen.
    4. Press Q to quit.
"""

import cv2
import numpy as np
import argparse

clicks = []

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
        clicks.append((x, y))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",         required=True, help="Path to video file")
    p.add_argument("--real-distance", type=float, required=True,
                   help="Real-world distance between two clicks in metres")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("ERROR: Could not read video.")
        return

    original = frame.copy()
    cv2.namedWindow("Calibration — click 2 points")
    cv2.setMouseCallback("Calibration — click 2 points", on_mouse)

    print(f"[INFO] Click TWO points that are {args.real_distance:.2f} m apart in real life.")

    while True:
        display = original.copy()

        for i, (cx, cy) in enumerate(clicks):
            cv2.circle(display, (cx, cy), 6, (0, 255, 0), -1)
            cv2.putText(display, f"P{i+1}", (cx + 8, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if len(clicks) == 2:
            cv2.line(display, clicks[0], clicks[1], (0, 200, 255), 2)
            px_dist = np.hypot(
                clicks[1][0] - clicks[0][0],
                clicks[1][1] - clicks[0][1]
            )
            ppm = px_dist / args.real_distance
            msg = f"Pixel distance: {px_dist:.1f} px  |  PPM: {ppm:.2f} px/m"
            cv2.putText(display, msg, (20, display.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
            print(f"\n[RESULT] Pixel distance : {px_dist:.1f} px")
            print(f"[RESULT] Real distance  : {args.real_distance} m")
            print(f"[RESULT] ✅  Use --ppm {ppm:.2f} in speed_detector.py\n")

        hint = "Click 2 points" if len(clicks) < 2 else "Press Q to quit"
        cv2.putText(display, hint, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Calibration — click 2 points", display)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
