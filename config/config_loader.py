import os

import yaml
from dotenv import load_dotenv

load_dotenv()


class Config:
    def __init__(self, path="config/config.yaml"):
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        # Non-sensitive config values
        self.FRAME_SKIP = data["FRAME_SKIP"]
        self.CONF_THRESHOLD = data["CONF_THRESHOLD"]
        self.FACE_MATCH_THRESHOLD = data["FACE_MATCH_THRESHOLD"]
        self.FACE_RUN_INTERVAL = data["FACE_RUN_INTERVAL"]
        self.MIN_FACE_SIZE = data["MIN_FACE_SIZE"]
        self.TRACK_VISIBILITY_TIMEOUT_FRAMES = data.get("TRACK_VISIBILITY_TIMEOUT_FRAMES", 40)
        self.YOLO_MODEL_PATH = data["YOLO_MODEL_PATH"]
        self.YOLO_ONNX_MODEL_PATH = data.get("YOLO_ONNX_MODEL_PATH", "model/yolo/yolov8n.onnx")
        self.FACE_DB_DIR = data["FACE_DB_DIR"]
        self.FACE_RECOGNITION_MODEL = data.get("FACE_RECOGNITION_MODEL", "buffalo_l")
        self.FACE_RECOGNITION_DET_SIZE = data.get("FACE_RECOGNITION_DET_SIZE", 640)
        self.CAPTURE_WIDTH = data.get("CAPTURE_WIDTH", 960)
        self.CAPTURE_HEIGHT = data.get("CAPTURE_HEIGHT", 540)
        self.YOLO_IMG_SIZE = data.get("YOLO_IMG_SIZE", 640)
        self.YOLO_IOU = data.get("YOLO_IOU", 0.5)

        # Sensitive config values from environment
        self.RTSP_URL = os.getenv("RTSP_URL")
        self.VIDEO_FILE_PATH = os.getenv("VIDEO_FILE_PATH")
        self.USE_VIDEO_FILE = os.getenv("USE_VIDEO_FILE", "False").strip().lower() in ("1", "true", "yes", "on")
