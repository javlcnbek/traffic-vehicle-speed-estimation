# Vehicle Speed Detection — Portfolio Projects

A progressive series of computer vision projects that detect and estimate
the speed of vehicles in video footage, going from classical CV techniques
up to deep learning pipelines.

---

## Projects

| # | Project | Method | Difficulty | GPU needed |
|---|---------|--------|------------|------------|
| 1 | [Background Subtraction Speed Estimator](./01-background-subtraction/) | MOG2 + Tripwires | ⭐ | ❌ |
| 2 | Optical Flow Tracker | Lucas-Kanade + Homography | ⭐⭐ | ❌ |
| 3 | YOLO + DeepSORT Speed Camera | YOLOv8 + Multi-object tracking | ⭐⭐⭐ | ✅ (recommended) |
| 4 | Analytics Dashboard | Project 3 + Streamlit UI | ⭐⭐⭐ | ✅ (recommended) |

---

## Quickstart (Project 1)

```bash
cd 01-background-subtraction
pip install -r requirements.txt
python calibrate.py --video your_video.mp4 --real-distance 3.7
python speed_detector.py --video your_video.mp4 --ppm <value_from_calibration>
```

---

## Test videos

Good free sources for traffic footage:
- [UA-DETRAC dataset](http://detrac-db.rit.albany.edu/)
- [MIO-TCD dataset](http://tcd.miovision.com/)
- YouTube: search "traffic camera overhead" and download with `yt-dlp`

```bash
pip install yt-dlp
yt-dlp "https://www.youtube.com/watch?v=VIDEO_ID" -o data/sample_videos/traffic.mp4
```

---

## System requirements

Tested on:
- **CPU:** AMD Ryzen 7 2700
- **GPU:** NVIDIA GTX 960 2GB (Projects 3–4 use CUDA, YOLOv8n recommended)
- **RAM:** 16 GB
- **Python:** 3.10 / 3.11
- **OS:** Windows 10/11 or Ubuntu 22.04
