class SimpleTrack:
    def __init__(self, track_id, bbox):
        self.track_id = track_id
        self.bbox = bbox
        self.confirmed = True

    def is_confirmed(self):
        return self.confirmed

    def to_ltrb(self):
        x, y, w, h = self.bbox
        return [x, y, x + w, y + h]


class Tracker:
    def __init__(self, disappearance_timeout_frames=40):
        self.track_id = 1
        self.last_bbox = None
        self.last_tracks = []
        self.disappearance_timeout_frames = disappearance_timeout_frames
        self.missing_frames = 0

    def _select_primary_detection(self, detections):
        if not detections:
            return None

        if len(detections) == 1:
            return detections[0]

        def score(detection):
            bbox, confidence, _class = detection
            x, y, w, h = bbox
            area = max(0, w) * max(0, h)
            return (confidence, area)

        return max(detections, key=score)

    def update(self, detections, frame):
        best_detection = self._select_primary_detection(detections)

        if best_detection is None:
            if self.last_bbox is None:
                self.last_tracks = []
                self.missing_frames = 0
                return self.last_tracks

            self.missing_frames += 1
            if self.missing_frames >= self.disappearance_timeout_frames:
                self.last_tracks = []
                return self.last_tracks

            self.last_tracks = [SimpleTrack(self.track_id, self.last_bbox)]
            return self.last_tracks

        bbox, confidence, _class = best_detection
        self.last_bbox = bbox
        self.missing_frames = 0
        self.last_tracks = [SimpleTrack(self.track_id, bbox)]
        return self.last_tracks
