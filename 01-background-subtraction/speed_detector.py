"""
Project 1: Vehicle Speed Detector — Background Subtraction
============================================================
Method: MOG2 background subtraction + contour tracking across
        two virtual tripwire lines to compute speed.

Usage:
    python speed_detector.py --video path/to/video.mp4 --ppm 8.0

Arguments:
    --video     Path to input video file
    --ppm       Pixels per meter (calibration value, default: 8.0)
    --fps       Override FPS detection (optional)
    --save      Save output video to file (optional, e.g. output.avi)
    --no-display  Run headless (no GUI window)

Calibration tip:
    Find an object of known width in the frame (e.g. a lane = ~3.7m).
    Count how many pixels wide it is, then: ppm = pixels / meters
"""

import cv2
import numpy as np
import argparse
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

LINE_COLOR_A      = (0, 255, 255)   # Yellow — tripwire A
LINE_COLOR_B      = (255, 100,   0) # Blue   — tripwire B
BOX_COLOR         = (0, 255, 0)     # Green  — tracked vehicle
TEXT_COLOR        = (255, 255, 255) # White
ALERT_COLOR       = (0, 0, 255)     # Red    — speeding alert
SPEED_LIMIT_KMH   = 60             # Vehicles above this shown in red
MIN_CONTOUR_AREA  = 1200           # Filter out small noise blobs
MAX_CONTOUR_AREA  = 120_000        # Filter out full-frame blobs


# ─────────────────────────────────────────────
#  Data classes
# ─────────────────────────────────────────────

@dataclass
class Vehicle:
    """Tracks a single vehicle blob across frames."""
    cx: int                          # Current centroid X
    cy: int                          # Current centroid Y
    bbox: tuple                      # (x, y, w, h)
    first_seen: float = 0.0
    time_A: Optional[float] = None   # Timestamp when it crossed line A
    time_B: Optional[float] = None   # Timestamp when it crossed line B
    speed_kmh: Optional[float] = None
    active: bool = True
    frames_missing: int = 0

    def crossed_line(self, line_y: int, prev_cy: int) -> bool:
        """True if centroid moved from one side of line_y to the other."""
        return (prev_cy < line_y <= self.cy) or (prev_cy > line_y >= self.cy)


# ─────────────────────────────────────────────
#  Tracker
# ─────────────────────────────────────────────

class VehicleTracker:
    """Simple nearest-neighbour tracker for detected blobs."""

    def __init__(self, max_distance: int = 80, max_missing: int = 10):
        self.next_id      = 0
        self.vehicles: dict[int, Vehicle] = {}
        self.prev_centroids: dict[int, tuple] = {}
        self.max_distance = max_distance
        self.max_missing  = max_missing
        self.speed_log: list[dict] = []  # All computed speeds

    def update(self, detections: list[tuple], timestamp: float,
               line_A_y: int, line_B_y: int, ppm: float) -> dict:
        """
        Match new detections to existing tracks, update positions,
        check tripwire crossings.

        detections: list of (cx, cy, x, y, w, h)
        Returns active vehicle dict.
        """
        matched_ids = set()

        for cx, cy, x, y, w, h in detections:
            best_id   = None
            best_dist = self.max_distance

            for vid, vehicle in self.vehicles.items():
                if not vehicle.active:
                    continue
                dist = np.hypot(cx - vehicle.cx, cy - vehicle.cy)
                if dist < best_dist:
                    best_dist = dist
                    best_id   = vid

            if best_id is None:
                # New vehicle
                best_id = self.next_id
                self.next_id += 1
                self.vehicles[best_id] = Vehicle(
                    cx=cx, cy=cy, bbox=(x, y, w, h),
                    first_seen=timestamp
                )
                self.prev_centroids[best_id] = (cx, cy)
            else:
                # Update existing
                prev_cy = self.prev_centroids.get(best_id, (cx, cy))[1]
                v = self.vehicles[best_id]
                v.cx, v.cy, v.bbox = cx, cy, (x, y, w, h)
                v.frames_missing = 0

                # Tripwire A crossing
                if v.time_A is None and v.crossed_line(line_A_y, prev_cy):
                    v.time_A = timestamp

                # Tripwire B crossing
                if v.time_A is not None and v.time_B is None \
                        and v.crossed_line(line_B_y, prev_cy):
                    v.time_B = timestamp
                    dt = v.time_B - v.time_A
                    distance_px = abs(line_B_y - line_A_y)
                    distance_m  = distance_px / ppm
                    if dt > 0:
                        speed_ms  = distance_m / dt
                        v.speed_kmh = speed_ms * 3.6
                        self.speed_log.append({
                            "vehicle_id": best_id,
                            "speed_kmh":  round(v.speed_kmh, 1),
                            "timestamp":  round(timestamp, 2),
                        })

                self.prev_centroids[best_id] = (cx, cy)

            matched_ids.add(best_id)

        # Mark unmatched tracks
        for vid, vehicle in self.vehicles.items():
            if vid not in matched_ids and vehicle.active:
                vehicle.frames_missing += 1
                if vehicle.frames_missing > self.max_missing:
                    vehicle.active = False

        return {vid: v for vid, v in self.vehicles.items() if v.active}


# ─────────────────────────────────────────────
#  Detector
# ─────────────────────────────────────────────

class SpeedDetector:
    def __init__(self, video_path: str, ppm: float,
                 fps_override: Optional[float],
                 save_path: Optional[str],
                 display: bool):

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        self.fps = fps_override or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.ppm = ppm
        self.display = display

        width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Tripwire positions (⅓ and ⅔ of frame height)
        self.line_A_y = height // 3
        self.line_B_y = (height * 2) // 3

        # Background subtractor
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=50, detectShadows=True
        )

        self.tracker = VehicleTracker()
        self.frame_count = 0
        self.start_time  = time.time()

        # Video writer
        self.writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self.writer = cv2.VideoWriter(
                save_path, fourcc, self.fps, (width, height)
            )

        print(f"[INFO] Video: {width}x{height} @ {self.fps:.1f} FPS")
        print(f"[INFO] PPM calibration: {ppm} px/m")
        print(f"[INFO] Tripwire A: y={self.line_A_y}  Tripwire B: y={self.line_B_y}")
        print(f"[INFO] Speed limit: {SPEED_LIMIT_KMH} km/h")
        print("[INFO] Press Q to quit.\n")

    # ── Frame processing ──────────────────────

    def process_frame(self, frame: np.ndarray, timestamp: float):
        fg_mask = self.bg_sub.apply(frame)

        # Remove shadows (gray = 127) and keep only white (255)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            detections.append((cx, cy, x, y, w, h))

        active = self.tracker.update(
            detections, timestamp, self.line_A_y, self.line_B_y, self.ppm
        )
        return active, fg_mask

    # ── Drawing ───────────────────────────────

    def draw(self, frame: np.ndarray, active: dict) -> np.ndarray:
        h, w = frame.shape[:2]

        # Tripwires
        cv2.line(frame, (0, self.line_A_y), (w, self.line_A_y), LINE_COLOR_A, 2)
        cv2.line(frame, (0, self.line_B_y), (w, self.line_B_y), LINE_COLOR_B, 2)
        cv2.putText(frame, "LINE A", (10, self.line_A_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, LINE_COLOR_A, 1)
        cv2.putText(frame, "LINE B", (10, self.line_B_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, LINE_COLOR_B, 1)

        # Vehicles
        for vid, v in active.items():
            x, y, bw, bh = v.bbox
            color = ALERT_COLOR if (v.speed_kmh or 0) > SPEED_LIMIT_KMH else BOX_COLOR
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

            label = f"ID:{vid}"
            if v.speed_kmh is not None:
                label += f"  {v.speed_kmh:.1f} km/h"
            elif v.time_A is not None:
                label += "  timing..."

            cv2.putText(frame, label, (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # HUD overlay
        fps_now = self.frame_count / max(time.time() - self.start_time, 1e-9)
        speeds  = [v.speed_kmh for v in active.values() if v.speed_kmh]
        hud_lines = [
            f"Frame : {self.frame_count}",
            f"FPS   : {fps_now:.1f}",
            f"Active: {len(active)}",
            f"Logged: {len(self.tracker.speed_log)}",
        ]
        if speeds:
            hud_lines.append(f"Avg   : {np.mean(speeds):.1f} km/h")

        for i, line in enumerate(hud_lines):
            cv2.putText(frame, line, (w - 195, 22 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_COLOR, 1)

        return frame

    # ── Main loop ─────────────────────────────

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            timestamp = self.frame_count / self.fps  # seconds

            active, fg_mask = self.process_frame(frame, timestamp)
            output = self.draw(frame.copy(), active)

            if self.writer:
                self.writer.write(output)

            if self.display:
                cv2.imshow("Speed Detector — Press Q to quit", output)
                cv2.imshow("Foreground Mask", fg_mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        self.cleanup()

    # ── Cleanup & report ─────────────────────

    def cleanup(self):
        self.cap.release()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()
        self.print_report()

    def print_report(self):
        log = self.tracker.speed_log
        print("\n" + "=" * 45)
        print("  SPEED DETECTION REPORT")
        print("=" * 45)
        print(f"  Total frames processed : {self.frame_count}")
        print(f"  Total vehicles logged  : {len(log)}")
        if log:
            speeds = [e["speed_kmh"] for e in log]
            print(f"  Average speed          : {np.mean(speeds):.1f} km/h")
            print(f"  Max speed              : {max(speeds):.1f} km/h")
            print(f"  Min speed              : {min(speeds):.1f} km/h")
            over = sum(1 for s in speeds if s > SPEED_LIMIT_KMH)
            print(f"  Over {SPEED_LIMIT_KMH} km/h           : {over} vehicle(s)")
            print("\n  --- Per-vehicle log ---")
            for entry in log:
                flag = " ⚠ SPEEDING" if entry["speed_kmh"] > SPEED_LIMIT_KMH else ""
                print(f"  ID {entry['vehicle_id']:>3} | "
                      f"{entry['speed_kmh']:>6.1f} km/h | "
                      f"t={entry['timestamp']:>7.2f}s{flag}")
        print("=" * 45 + "\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Vehicle Speed Detector (Background Subtraction)")
    p.add_argument("--video",      required=True,         help="Path to input video file")
    p.add_argument("--ppm",        type=float, default=8.0, help="Pixels per meter (calibration)")
    p.add_argument("--fps",        type=float, default=None, help="Override video FPS")
    p.add_argument("--save",       type=str,   default=None, help="Save output to this .avi path")
    p.add_argument("--no-display", action="store_true",   help="Run without GUI window")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detector = SpeedDetector(
        video_path=args.video,
        ppm=args.ppm,
        fps_override=args.fps,
        save_path=args.save,
        display=not args.no_display,
    )
    detector.run()
