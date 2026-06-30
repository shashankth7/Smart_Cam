from ultralytics import YOLO
from config.config_loader import Config
import torch

config = Config()

def get_pt_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"

class YOLODetector:
    def __init__(self):
        model_path = config.YOLO_ONNX_MODEL_PATH or config.YOLO_MODEL_PATH
        self.model_path = model_path
        self.is_onnx = model_path.endswith(".onnx")
        self.model = YOLO(model_path, task="detect")

        if not self.is_onnx:
            device = get_pt_device()
            self.model.to(device)
            self.model.model.half()  # Use half precision for faster inference
        else:
            device = "cpu"

        self.device = device
        print(f"Using device: {device}, model: {model_path}", "(ONNX)" if self.is_onnx else "(PT)")

    def detect(self, frame):
        confidence_levels = [config.CONF_THRESHOLD]
        if config.CONF_THRESHOLD > 0.15:
            confidence_levels.append(0.15)
        if config.CONF_THRESHOLD > 0.1:
            confidence_levels.append(0.1)

        for conf_threshold in confidence_levels:
            results = self.model(
                frame,
                device=self.device,
                conf=conf_threshold,
                iou=config.YOLO_IOU,
                imgsz=config.YOLO_IMG_SIZE,
                verbose=False,
            )[0]

            detections = []

            for r in results.boxes.data:
                x1, y1, x2, y2, conf, cls = r

                if int(cls) == 0:  # person
                    detections.append((
                        [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                        float(conf),
                        'person'
                    ))

            if detections:
                return detections

        return []
