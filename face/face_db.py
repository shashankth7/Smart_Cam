import os
import pickle
import cv2
import face_recognition
from config.config_loader import Config

config = Config()

class FaceDB:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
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
                self.known_encodings.append(enc)
                self.known_names.append(person_name)

        print(f"[INFO] Loaded {len(self.known_names)} faces")

    def add_face(self, face_img, name):
        person_path = os.path.join(config.FACE_DB_DIR, name)
        os.makedirs(person_path, exist_ok=True)

        img_count = len([f for f in os.listdir(person_path) if f.endswith(".jpg")]) + 1

        img_path = os.path.join(person_path, f"sample_{img_count}.jpg")
        cv2.imwrite(img_path, face_img)

        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)

        if len(encodings) == 0:
            print("[WARNING] No face found")
            return

        encoding = encodings[0]

        pkl_path = os.path.join(person_path, f"{name}.pkl")

        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
        else:
            data = []

        data.append(encoding)

        with open(pkl_path, "wb") as f:
            pickle.dump(data, f)

        print(f"[INFO] Saved {name}")
        self.load_db()