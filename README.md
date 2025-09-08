# 🎨 Virtual Painter

Control a virtual paint canvas using your hands and a webcam. This project uses **OpenCV** and **Mediapipe** for real-time hand tracking.

## Features
- Draw with your index finger.
- Select brush/eraser from a header bar using gestures (index + middle up).
- Immediate visual feedback and simple UI.
- Press `q` to quit.

## Requirements
- Python 3.9 (recommended)
- Webcam

## Installation (Conda recommended)
```bash
conda env create -f environment.yml
conda activate virtual-painter
```
> `mediapipe` is installed via pip inside the conda env (declared in `environment.yml`).

### Alternative (pip)
```bash
pip install -r requirements.txt
```

## Run
```bash
python virtual_painter.py
```

## Controls
- **Index + middle up**: select tool from header (green = brush, black = eraser).
- **Only index up**: draw.
- **Press `q`**: quit.

## Project Structure
```
virtual-painter/
├─ hand_tracking.py
├─ virtual_painter.py
├─ images/               # header UI images (three images expected)
├─ environment.yml
├─ requirements.txt
└─ README.md
```

## Notes / Troubleshooting
You might see EGL / OpenGL warnings on some systems (e.g., falling back to ES 2). They’re harmless.
To reduce logs:
```bash
export GLOG_minloglevel=2
export TF_CPP_MIN_LOG_LEVEL=2
```

## Versioning
This repository follows **Semantic Versioning** (SemVer). Current version is **v1.0.0**.
To tag the release after your first commit:
```bash
git tag -a v1.0.0 -m "Initial release"
git push origin v1.0.0
```

## License
Choose a license (MIT recommended) and add a `LICENSE` file.
# virtual-painter
