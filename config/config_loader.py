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
        self.YOLO_MODEL_PATH = data["YOLO_MODEL_PATH"]
        self.FACE_DB_DIR = data["FACE_DB_DIR"]

        # Sensitive config values from environment
        self.RTSP_URL = os.getenv("RTSP_URL")
