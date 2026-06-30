import os
import pickle
import cv2
import numpy as np
from insightface import app
from config.config_loader import Config

config = Config()

class FaceDB:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.recognizer = app.FaceAnalysis(name=config.FACE_RECOGNITION_MODEL)
        self.recognizer.prepare(ctx_id=0, det_size=(config.FACE_RECOGNITION_DET_SIZE, config.FACE_RECOGNITION_DET_SIZE))
        self.load_db()

    def load_db(self):
        self.known_encodings = []
        self.known_names = []

        if not os.path.exists(config.FACE_DB_DIR):
            return

        for person_name in os.listdir(config.FACE_DB_DIR):
            person_path = os.path.join(config.FACE_DB_DIR, person_name)

            if not os.path.isdir(person_path):
                continue

            pkl_path = os.path.join(person_path, f"{person_name}.pkl")

            if not os.path.exists(pkl_path):
                continue

            with open(pkl_path, "rb") as f:
                encodings = pickle.load(f)

            for enc in encodings:
                self.known_encodings.append(np.asarray(enc, dtype=np.float32))
                self.known_names.append(person_name)

        print(f"[INFO] Loaded {len(self.known_names)} faces")

    def get_embedding(self, face_img):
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

    def add_face(self, face_img, name):
        person_path = os.path.join(config.FACE_DB_DIR, name)
        os.makedirs(person_path, exist_ok=True)

        img_count = len([f for f in os.listdir(person_path) if f.endswith(".jpg")]) + 1

        img_path = os.path.join(person_path, f"sample_{img_count}.jpg")
        cv2.imwrite(img_path, face_img)

        embedding = self.get_embedding(face_img)
        if embedding is None:
            print("[WARNING] No face found or embedding failed")
            return

        pkl_path = os.path.join(person_path, f"{name}.pkl")

        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
        else:
            data = []

        data.append(embedding.tolist())

        with open(pkl_path, "wb") as f:
            pickle.dump(data, f)

        print(f"[INFO] Saved {name}")
        self.load_db()
