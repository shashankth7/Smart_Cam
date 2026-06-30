import cv2
import face_recognition
from config.config_loader import Config

config = Config()

class FaceRecognizer:
    def __init__(self, face_db):
        self.face_db = face_db

    def recognize(self, face_img):
        if face_img is None or getattr(face_img, "size", 0) == 0:
            return "Unknown"

        try:
            if len(face_img.shape) == 3:
                rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            else:
                return "Unknown"

            locations = face_recognition.face_locations(rgb, model="hog")
            if len(locations) == 0:
                return "Unknown"

            encodings = face_recognition.face_encodings(
                rgb,
                known_face_locations=locations,
                num_jitters=0
            )
        except Exception as exc:
            print(f"[WARNING] Face recognition failed: {exc}")
            return "Unknown"

        for encoding in encodings:
            try:
                matches = face_recognition.compare_faces(
                    self.face_db.known_encodings,
                    encoding,
                    tolerance=config.FACE_MATCH_THRESHOLD
                )
            except Exception as exc:
                print(f"[WARNING] Face comparison failed: {exc}")
                return "Unknown"

            if True in matches:
                idx = matches.index(True)
                return self.face_db.known_names[idx]

        return "Unknown"