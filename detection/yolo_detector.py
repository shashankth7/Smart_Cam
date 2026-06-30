from ultralytics import YOLO
from config.config_loader import Config
import torch

config = Config()

device = "mps" if torch.backends.mps.is_available() else "cpu"

class YOLODetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL_PATH)
        self.model.to(device)
        self.model.model.half()  # Use half precision for faster inference
        print(f"Using device: {device}")

    def detect(self, frame):
        results = self.model(frame, device=device, conf=config.CONF_THRESHOLD)[0]

        detections = []

        for r in results.boxes.data:
            x1, y1, x2, y2, conf, cls = r

            if int(cls) == 0:  # person
                detections.append((
                    [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                    float(conf),
                    'person'
                ))

        return detections