import cv2
from config.config_loader import Config

from detection.yolo_detector import YOLODetector
from tracking.tracker import Tracker
from face.face_db import FaceDB
from face.face_recognizer import FaceRecognizer
from utils.image_utils import safe_crop

config = Config()

# INIT
detector = YOLODetector()
tracker = Tracker()
face_db = FaceDB()
recognizer = FaceRecognizer(face_db)

cap = cv2.VideoCapture(config.RTSP_URL)


# NEW: Track-wise face processing control
track_last_processed_frame = {}
id_name_map = {}

track_hit_count = {}

frame_count = 0
last_crop = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % config.FRAME_SKIP != 0:
        continue

    detections = detector.detect(frame)
    tracks = tracker.update(detections, frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())

        name = id_name_map.get(track_id, "Unknown")

        # -------------------------------------------------
        # ✅ OPTIMIZED FACE RECOGNITION TRIGGER
        # -------------------------------------------------
        should_run_face = False

        if name == "Unknown":

            bbox_w = x2 - x1
            bbox_h = y2 - y1

            # Condition 1: Minimum face size
            if bbox_w > config.MIN_FACE_SIZE and bbox_h > config.MIN_FACE_SIZE:

                last_frame = track_last_processed_frame.get(
                    track_id, -config.FACE_RUN_INTERVAL
                )

                # Condition 2: Run every N frames
                if frame_count - last_frame >= config.FACE_RUN_INTERVAL:
                    should_run_face = True
                    track_last_processed_frame[track_id] = frame_count

        # -------------------------------------------------
        # RUN FACE RECOGNITION ONLY WHEN NEEDED
        # -------------------------------------------------
        if should_run_face:
            crop = safe_crop(frame, x1, y1, x2, y2)

            if crop is not None:
                last_crop = crop

                detected_name = recognizer.recognize(crop)

                # -----------------------------------------
                # ✅ CONFIDENCE LOCKING (ADD HERE)
                # -----------------------------------------
                if detected_name != "Unknown":

                    # Increase hit count
                    track_hit_count[track_id] = track_hit_count.get(track_id, 0) + 1

                    # Lock identity after 3 consistent matches
                    if track_hit_count[track_id] >= 3:
                        id_name_map[track_id] = detected_name
                        name = detected_name

                else:
                    # Optional: reset if mismatch (prevents wrong locking)
                    track_hit_count[track_id] = 0

        # -------------------------------------------------
        # DRAW
        # -------------------------------------------------
        name = id_name_map.get(track_id, name)

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} (ID:{track_id})",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.imshow("Smart Gate Camera", frame)

    key = cv2.waitKey(1)

    # -------------------------------------------------
    # ADD FACE (Manual)
    # -------------------------------------------------
    if key == ord('a'):
        name = input("Enter name: ").strip()

        if last_crop is not None:
            face_db.add_face(last_crop, name)
        else:
            print("[ERROR] No valid face to save")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()