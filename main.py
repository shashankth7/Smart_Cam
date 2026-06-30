import queue
import threading
import time

import cv2
from config.config_loader import Config

from UI.ui_manager import UIManager
from detection.yolo_detector import YOLODetector
from tracking.tracker import Tracker
from face.face_db import FaceDB
from face.face_recognizer import FaceRecognizer
from utils.image_utils import safe_crop

cv2.setUseOptimized(True)
cv2.setNumThreads(4)

config = Config()

source = config.VIDEO_FILE_PATH if config.USE_VIDEO_FILE else config.RTSP_URL
if source is None:
    raise ValueError("No video source configured: set VIDEO_FILE_PATH or RTSP_URL in .env")

cap = cv2.VideoCapture(source)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# INIT
detector = YOLODetector()
tracker = Tracker(config.TRACK_VISIBILITY_TIMEOUT_FRAMES)
face_db = FaceDB()
recognizer = FaceRecognizer(face_db)
ui = UIManager(config)

capture_queue = queue.Queue(maxsize=5)
display_queue = queue.Queue(maxsize=5)
face_queue = queue.Queue(maxsize=5)
manual_face_queue = queue.Queue(maxsize=2)

stop_event = threading.Event()

track_last_processed_frame = {}
id_name_map = {}
track_hit_count = {}

last_crop = None
last_crop_lock = threading.Lock()
state_lock = threading.Lock()


def capture_thread():
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.resize(frame, (config.CAPTURE_WIDTH, config.CAPTURE_HEIGHT))

        try:
            capture_queue.put(frame, timeout=0.1)
        except queue.Full:
            continue


def face_input_thread():
    while not stop_event.is_set():
        try:
            crop = manual_face_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        if crop is None:
            continue

        name = input("Enter name for unknown face: ").strip()
        if name:
            face_db.add_face(crop, name)
            ui.set_status(f"Saved face for {name}")
        else:
            ui.set_status("Face save canceled")


def face_thread():
    while not stop_event.is_set():
        try:
            track_id, crop = face_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        if crop is None:
            continue

        if not ui.is_recognition_enabled():
            continue

        detected_name = recognizer.recognize(crop)

        with state_lock:
            if detected_name != "Unknown":
                track_hit_count[track_id] = track_hit_count.get(track_id, 0) + 1
                if track_hit_count[track_id] >= 3:
                    id_name_map[track_id] = detected_name
            else:
                track_hit_count[track_id] = 0


def inference_thread():
    global last_crop
    frame_count = 0

    while not stop_event.is_set():
        try:
            frame = capture_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        frame_count += 1

        if ui.is_detection_enabled() and frame_count % config.FRAME_SKIP == 0:
            detections = detector.detect(frame)
        else:
            detections = []

        if not detections:
            tracks = tracker.update([], frame)
        else:
            tracks = tracker.update(detections, frame)

        with state_lock:
            current_name_map = dict(id_name_map)

        if ui.is_recognition_enabled():
            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                x1, y1, x2, y2 = map(int, track.to_ltrb())
                name = current_name_map.get(track_id, "Unknown")

                if name == "Unknown":
                    bbox_w = x2 - x1
                    bbox_h = y2 - y1

                    if bbox_w > config.MIN_FACE_SIZE and bbox_h > config.MIN_FACE_SIZE:
                        last_frame = track_last_processed_frame.get(track_id, -config.FACE_RUN_INTERVAL)
                        if frame_count - last_frame >= config.FACE_RUN_INTERVAL:
                            track_last_processed_frame[track_id] = frame_count
                            crop = safe_crop(frame, x1, y1, x2, y2)
                            if crop is not None:
                                with last_crop_lock:
                                    last_crop = crop.copy()
                                try:
                                    face_queue.put((track_id, crop), timeout=0.1)
                                except queue.Full:
                                    pass

        try:
            display_queue.put((frame.copy(), tracks), timeout=0.1)
        except queue.Full:
            pass


capture_worker = threading.Thread(target=capture_thread, daemon=True)
face_worker = threading.Thread(target=face_thread, daemon=True)
inference_worker = threading.Thread(target=inference_thread, daemon=True)
manual_face_worker = threading.Thread(target=face_input_thread, daemon=True)

capture_worker.start()
face_worker.start()
inference_worker.start()
manual_face_worker.start()

try:
    last_frame_time = time.time()

    while not stop_event.is_set():
        try:
            frame, tracks = display_queue.get(timeout=0.2)
        except queue.Empty:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                stop_event.set()
            elif key == ord("a"):
                with last_crop_lock:
                    crop = last_crop.copy() if last_crop is not None else None
                if crop is not None:
                    try:
                        manual_face_queue.put(crop, timeout=0.1)
                    except queue.Full:
                        pass
                else:
                    ui.set_status("No valid face to save")
            elif key in (ord("d"), ord("r")):
                action = ui.process_key(key)
                if action == "toggle_detection":
                    ui.set_status("Detection toggled")
                elif action == "toggle_recognition":
                    ui.set_status("Recognition toggled")
            continue

        current_time = time.time()
        fps = 1.0 / max(1e-6, current_time - last_frame_time)
        last_frame_time = current_time
        ui.update_fps(fps)

        with state_lock:
            current_name_map = dict(id_name_map)

        visible_names = []
        for track in tracks:
            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            name = current_name_map.get(track_id, "Unknown")
            is_confirmed = track.is_confirmed()
            color = (0, 255, 0) if is_confirmed and name != "Unknown" else (0, 255, 255) if is_confirmed else (0, 0, 255)

            pad = 12
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(frame.shape[1], x2 + pad)
            y2 = min(frame.shape[0], y2 + pad)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
            label = f"{name if name != 'Unknown' else 'Unknown'} (ID:{track_id})"
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            if is_confirmed:
                visible_names.append(name)

        ui.update_visible_persons(list(dict.fromkeys(visible_names)))
        frame = ui.render(frame)
        cv2.imshow("Smart Gate Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        action = ui.process_key(key)
        if action == "quit":
            stop_event.set()
            break
        elif action == "toggle_detection":
            ui.set_status("Detection toggled")
        elif action == "toggle_recognition":
            ui.set_status("Recognition toggled")
        elif action == "add_unknown":
            with last_crop_lock:
                crop = last_crop.copy() if last_crop is not None else None
            if crop is not None:
                try:
                    manual_face_queue.put(crop, timeout=0.1)
                except queue.Full:
                    ui.set_status("Manual face queue full")
            else:
                ui.set_status("No valid face to save")

except KeyboardInterrupt:
    stop_event.set()

capture_worker.join(timeout=1)
face_worker.join(timeout=1)
inference_worker.join(timeout=1)
manual_face_worker.join(timeout=1)

cap.release()
cv2.destroyAllWindows()
