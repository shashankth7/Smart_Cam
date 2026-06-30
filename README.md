# Smart Cam

Smart Cam is a Python-based real-time video analytics system that combines object detection, tracking, and face recognition to identify people in a camera stream. It uses YOLO for person detection, Deep SORT for tracking, and InsightFace for face embedding and matching.

## Features

- Real-time person detection using YOLOv8
- Multi-object tracking with a single persistent track per detected person
- Face recognition against a local face database stored in model/face_DB
- Manual face enrollment during runtime
- Support for RTSP streams and local video files via .env
- Visible bounding boxes and identity labels on the live preview

## Project Structure

- `main.py` - Main application loop that captures video, detects people, tracks objects, and triggers face recognition.
- `config/config.yaml` - Model paths, thresholds, and timing configuration.
- `config/config_loader.py` - Loads YAML config and environment variables from .env.
- `detection/yolo_detector.py` - YOLO-based person detection module.
- `tracking/tracker.py` - Single-track tracker integration for stable IDs.
- `face/face_db.py` - Local face database loader and face enrollment helper.
- `face/face_recognizer.py` - InsightFace-based face recognition logic.
- `UI/ui_manager.py` - Live preview status and controls overlay.
- `utils/image_utils.py` - Image utilities for safe cropping and image handling.
- `model/face_DB/` - Stored face database folders and embedding files.
- `model/yolo/` - YOLO model weights.

## Requirements

Install required Python packages:

```bash
pip install -r requirements.txt
```

Recommended Python versions: 3.8, 3.9, 3.10, or 3.11.

## Configuration

Create a `.env` file in the project root and set one of the video sources:

- `RTSP_URL` - RTSP camera stream URL.
- `VIDEO_FILE_PATH` - Local video file path.
- `USE_VIDEO_FILE` - Set to `True` to use the local video file instead of RTSP.

The YAML config in `config/config.yaml` controls the rest:

- `FRAME_SKIP` - Process every Nth frame for performance.
- `CONF_THRESHOLD` - YOLO detection confidence threshold.
- `FACE_MATCH_THRESHOLD` - Face recognition tolerance.
- `FACE_RUN_INTERVAL` - Minimum frames between face recognition attempts for the same track.
- `MIN_FACE_SIZE` - Minimum detected person bounding box size before attempting face recognition.
- `YOLO_ONNX_MODEL_PATH` - Path to the ONNX YOLO model.
- `FACE_DB_DIR` - Folder where face embeddings and saved face images are stored.

## Usage

Run the main application:

```bash
python main.py
```

Controls while running:

- Press `a` to manually add a face to the database. When prompted, enter the person name.
- Press `d` to toggle detection on/off.
- Press `r` to toggle recognition on/off.
- Press `q` to quit the application.

## Face Database

The application stores recognized face embeddings under `model/face_DB/<person_name>/`. Each person gets a `.pkl` file with their saved embeddings and sample images.

Example `.env`:

```env
RTSP_URL=rtsp://admin:password@<IP_ADDRESS>:5543/live/channel1
# or
VIDEO_FILE_PATH=/path/to/video.mp4
USE_VIDEO_FILE=True
```

## Notes

- The system is optimized to avoid running face recognition on every frame.
- Detection and face recognition run on CPU by default on this Mac setup.
- Make sure the YOLO model files and the face database folder exist before running the app.
- If you use a local video file, the app will read it from `.env` instead of an RTSP stream.

## Author

Shashank Thakur
