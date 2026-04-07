# Traffic Vehicle Speed Estimation

## Environment
- Python 3.13
- Virtual env: vehicle-speed-estimation
- GPU: NVIDIA GTX 960 2GB (CUDA 13.0)

## Stack
- Project 1: OpenCV (MOG2), NumPy
- Project 2: OpenCV optical flow, NumPy
- Project 3: YOLOv8n, DeepSORT, PyTorch
- Project 4: Project 3 + Streamlit dashboard

## Commands
- Activate env: `.\vehicle-speed-estimation\Scripts\Activate.ps1`
- Run P1: `python 01-background-subtraction/speed_detector.py --video data/sample_videos/traffic.mp4 --ppm 8.0`
- Run calibration: `python 01-background-subtraction/calibrate.py --video data/sample_videos/traffic.mp4 --real-distance 3.7`

## Rules
- YOLOv8n or YOLOv8s only (2GB VRAM limit)
- All scripts must have argparse CLI interface
- Always activate virtual env before running anything