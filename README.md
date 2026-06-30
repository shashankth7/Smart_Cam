# Smart Cam

Smart Cam is a Python-based real-time video analytics system that combines object detection, tracking, and face recognition to identify people in a camera stream. It uses YOLO for person detection, Deep SORT for tracking, and face-recognition for face identification.

## Features

- Real-time person detection using YOLOv8
- Multi-object tracking with Deep SORT
- Face recognition against a local face database
- Automatic identity locking for consistent recognition
- Manual face enrollment during runtime
- Support for RTSP camera streams

## Project Structure

- `main.py` - Main application loop that captures video, detects people, tracks objects, and triggers face recognition.
- `config.py` - Configuration values for RTSP stream, model paths, thresholds, and timing.
- `detection/yolo_detector.py` - YOLO-based person detection module.
- `tracking/tracker.py` - Deep SORT tracker integration.
- `face/face_db.py` - Local face database loader and face enrollment helper.
- `face/face_recognizer.py` - Face recognition logic using known face encodings.
- `utils/image_utils.py` - Image utilities for safe cropping and image handling.
- `model/face_DB/` - Stored face database folders and encoding files.
- `model/yolo/` - YOLO model weights.

## Requirements

Install required Python packages:

```bash
pip install -r requirements.txt
```

Recommended Python versions: 3.8, 3.9, 3.10, or 3.11.

## Configuration

Update `config.py` before running the project:

- `RTSP_URL` - RTSP camera stream URL.
- `YOLO_MODEL_PATH` - Path to the YOLO model weights file.
- `FACE_DB_DIR` - Folder where face encodings and saved face images are stored.
- `FRAME_SKIP` - Process every Nth frame for performance.
- `CONF_THRESHOLD` - YOLO detection confidence threshold.
- `FACE_MATCH_THRESHOLD` - Face recognition tolerance.
- `FACE_RUN_INTERVAL` - Minimum frames between face recognition attempts for the same track.
- `MIN_FACE_SIZE` - Minimum detected person bounding box size before attempting face recognition.

## Usage

Run the main application:

```bash
python main.py
```

Controls while running:

- Press `a` to manually add a face to the database. When prompted, enter the person name.
- Press `q` to quit the application.

## Face Database

The application stores recognized face encodings under `model/face_DB/<person_name>/`. Each person gets a `.pkl` file with their face encodings and saved sample images.

## config.py
'''bash
RTSP_URL = "<CAMERA_URL>"

YOLO_MODEL_PATH = "./model/yolo/yolov8n.pt"

FACE_DB_DIR = "./model/face_DB"

FRAME_SKIP = 5
CONF_THRESHOLD = 0.5
FACE_MATCH_THRESHOLD = 0.5
FACE_RUN_INTERVAL = 10
MIN_FACE_SIZE = 120
'''

## Notes

- The system is optimized to avoid running face recognition on every frame.
- A track is labeled as `Unknown` until consistent face recognition results are obtained.
- Make sure your YOLO model file exists at the configured path and the RTSP stream is reachable.

## Author

Shashank Thakur
