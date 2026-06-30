import threading

import cv2
import numpy as np


class UIManager:
    def __init__(self, config):
        self.config = config
        self._lock = threading.Lock()
        self.detection_enabled = True
        self.recognition_enabled = True
        self.status_message = "Ready"
        self.last_fps = 0.0
        self.min_fps = float("inf")
        self.max_fps = 0.0
        self.visible_persons = []

    def set_status(self, message):
        with self._lock:
            self.status_message = message

    def update_fps(self, fps):
        with self._lock:
            self.last_fps = fps
            self.min_fps = min(self.min_fps, fps)
            self.max_fps = max(self.max_fps, fps)

    def update_visible_persons(self, persons):
        with self._lock:
            self.visible_persons = persons[:6]

    def is_detection_enabled(self):
        with self._lock:
            return self.detection_enabled

    def is_recognition_enabled(self):
        with self._lock:
            return self.recognition_enabled

    def toggle_detection(self):
        with self._lock:
            self.detection_enabled = not self.detection_enabled
            self.status_message = "Detection ON" if self.detection_enabled else "Detection OFF"

    def toggle_recognition(self):
        with self._lock:
            self.recognition_enabled = not self.recognition_enabled
            self.status_message = "Recognition ON" if self.recognition_enabled else "Recognition OFF"

    def render(self, frame):
        h, w, _ = frame.shape
        panel_width = 320
        panel = np.full((h, panel_width, 3), 20, dtype=np.uint8)

        with self._lock:
            detection_state = "ON" if self.detection_enabled else "OFF"
            recognition_state = "ON" if self.recognition_enabled else "OFF"
            fps = self.last_fps
            min_fps = self.min_fps if self.min_fps != float("inf") else 0.0
            max_fps = self.max_fps
            visible = list(self.visible_persons)
            status = self.status_message

        margin = 15
        line_height = 30
        x = 10
        y = 40

        def put(text, offset=0, color=(220, 220, 220), scale=0.6, thickness=1):
            cv2.putText(
                panel,
                text,
                (x, y + offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

        put("Smart Cam Status", 0, (180, 180, 255), scale=0.8, thickness=2)
        put("" , line_height)
        put(f"FPS: {fps:.1f}", line_height * 2)
        put(f"Min FPS: {min_fps:.1f}", line_height * 3)
        put(f"Max FPS: {max_fps:.1f}", line_height * 4)
        put(f"Detection: {detection_state}", line_height * 5)
        put(f"Recognition: {recognition_state}", line_height * 6)
        put("", line_height * 7)
        put("Visible persons:", line_height * 8, (255, 255, 180), scale=0.65)

        for index, person in enumerate(visible):
            put(f"- {person}", line_height * (7 + index), (200, 200, 200), scale=0.55)

        panel_y = line_height * (8 + len(visible))
        put("", panel_y)
        put("Controls:", panel_y + line_height, (255, 220, 180), scale=0.65)
        put("q: Quit", panel_y + line_height * 2)
        put("d: Toggle detection", panel_y + line_height * 3)
        put("r: Toggle recognition", panel_y + line_height * 4)
        put("a: Add unknown face", panel_y + line_height * 5)

        status_y = h - margin
        cv2.putText(
            panel,
            f"Status: {status}",
            (x, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 255, 180),
            1,
            cv2.LINE_AA,
        )

        canvas = np.zeros((h, w + panel_width, 3), dtype=np.uint8)
        canvas[:, :w] = frame
        canvas[:, w:] = panel
        return canvas

    def process_key(self, key):
        if key == ord("q"):
            return "quit"

        if key == ord("d"):
            self.toggle_detection()
            return "toggle_detection"

        if key == ord("r"):
            self.toggle_recognition()
            return "toggle_recognition"

        if key == ord("a"):
            self.set_status("Saving unknown face. Enter name in console.")
            return "add_unknown"

        return None
