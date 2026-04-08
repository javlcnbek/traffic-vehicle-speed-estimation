# Project 1 — Vehicle Speed Detector (Background Subtraction)

Detects and estimates the speed of vehicles in pre-recorded video using
**MOG2 background subtraction** and two virtual **tripwire lines**.

No deep learning. No GPU required.

---

## How It Works

```
Video frame
    │
    ▼
MOG2 Background Subtractor  →  Foreground mask
    │
    ▼
Morphological cleanup  →  Contours
    │
    ▼
Nearest-neighbour tracker  →  Vehicle IDs + centroids
    │
    ▼
Tripwire A crossed?  →  record timestamp_A
Tripwire B crossed?  →  record timestamp_B
    │
    ▼
speed = (line_distance_m) / (timestamp_B − timestamp_A)  ×  3.6  →  km/h
```

### Tripwire layout

```
┌─────────────────────────────────┐
│                                 │  ← frame top
│  ─────── LINE A (1/3 height) ─  │  ← yellow line
│                                 │
│  ─────── LINE B (2/3 height) ─  │  ← blue line
│                                 │  ← frame bottom
└─────────────────────────────────┘
```

Vehicles crossing both lines in sequence get their transit time measured.
Speed is computed from the real-world distance between the lines (derived
from your PPM calibration).

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Step 1 — Calibrate (get your PPM value)

Find a known real-world distance visible in your video.
A standard road lane is **3.7 m** wide.

```bash
python calibrate.py --video traffic.mp4 --real-distance 3.7
```

- Click two points on the video frame that are 3.7 m apart in real life.
- The script prints your `--ppm` value (pixels per metre).

---

## Step 2 — Run the detector

```bash
python speed_detector.py --video traffic.mp4 --ppm 8.5
```

### Common options

| Flag | Default | Description |
|------|---------|-------------|
| `--video` | *(required)* | Path to input video |
| `--ppm` | `8.0` | Pixels per metre from calibration |
| `--fps` | auto | Override FPS if metadata is wrong |
| `--save output.avi` | off | Write annotated video to file |
| `--no-display` | off | Run headless (no window) |

### Example — save output

```bash
python speed_detector.py --video highway.mp4 --ppm 12.3 --save result.avi
```

---

## Tuning tips

| Problem | Fix |
|---------|-----|
| Too many ghost blobs | Increase `MIN_CONTOUR_AREA` in script |
| Vehicles not detected | Decrease `MIN_CONTOUR_AREA` or `varThreshold` in MOG2 |
| IDs keep switching | Increase `max_distance` in `VehicleTracker` |
| Speed wildly off | Re-run calibration; check `--fps` matches actual video |
| Camera shake interference | Stabilise video first with `ffmpeg` or `vidstab` |

---

## Output

At the end of each run a report is printed:

```
=============================================
  SPEED DETECTION REPORT
=============================================
  Total frames processed : 1800
  Total vehicles logged  : 14
  Average speed          : 48.3 km/h
  Max speed              : 71.2 km/h
  Over 60 km/h           : 3 vehicle(s)

  --- Per-vehicle log ---
  ID   2 |   45.1 km/h | t=  4.21s
  ID   5 |   71.2 km/h | t=  9.87s ⚠ SPEEDING
  ...
=============================================
```

---

## Limitations (and why that's fine for a portfolio)

- **Accuracy depends on PPM calibration** — a bird's-eye / orthographic camera angle
  gives the best results. Oblique angles introduce perspective error.
- **Occlusion** — vehicles overlapping will confuse the blob tracker.
- **Background changes** — sudden lighting shifts (clouds, headlights) can
  cause false detections.

These are exactly the problems that Projects 2 and 3 in this repo address!

---

## Files

```
01-background-subtraction/
├── speed_detector.py   ← main script
├── calibrate.py        ← PPM calibration tool
├── requirements.txt
└── README.md
```

---

## Next

➡ [Project 2 — Optical Flow Tracker](../02-optical-flow/README.md)
