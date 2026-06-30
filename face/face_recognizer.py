import cv2
import numpy as np
from config.config_loader import Config

config = Config()

class FaceRecognizer:
    def __init__(self, face_db):
        self.face_db = face_db
        self.recognizer = face_db.recognizer

    def _get_embedding(self, face_img):
        if face_img is None or getattr(face_img, "size", 0) == 0:
            return None

        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        faces = self.recognizer.get(rgb)
        if len(faces) == 0:
            return None

        embedding = np.asarray(faces[0].embedding, dtype=np.float32)
        if embedding.ndim != 1:
            embedding = embedding.reshape(-1)

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def _match_embedding(self, embedding):
        if embedding is None or len(self.face_db.known_encodings) == 0:
            return "Unknown", 0.0

        best_name = "Unknown"
        best_score = -1.0

        for known_embedding, name in zip(self.face_db.known_encodings, self.face_db.known_names):
            if known_embedding is None:
                continue

            known_embedding = np.asarray(known_embedding, dtype=np.float32).reshape(-1)
            if embedding.shape[0] != known_embedding.shape[0]:
                continue

            score = float(np.dot(embedding, known_embedding))
            if score > best_score:
                best_score = score
                best_name = name

        if best_score >= config.FACE_MATCH_THRESHOLD:
            return best_name, best_score

        return "Unknown", best_score

    def recognize(self, face_img):
        try:
            embedding = self._get_embedding(face_img)
        except Exception as exc:
            print(f"[WARNING] InsightFace recognition failed: {exc}")
            return "Unknown"

        name, score = self._match_embedding(embedding)
        return name
