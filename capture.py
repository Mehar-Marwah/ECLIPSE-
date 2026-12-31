"""Extract three RGB traces from a single webcam session."""
from threading import Lock

import cv2
import numpy as np


class Capture:
    duration = 35.0

    def __init__(self):
        self.lock = Lock()
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.rows = []
        self.start = None
        self.previous_face = None

    def snapshot(self):
        with self.lock:
            return list(self.rows)

    def receive(self, frame):
        seconds = frame.time
        if seconds is None:
            return frame
        with self.lock:
            if self.start is None:
                self.start = seconds
            elapsed = float(seconds - self.start)
            if self.rows and (self.rows[-1][0] >= self.duration or elapsed <= self.rows[-1][0]):
                return frame

            rgb = frame.to_ndarray(format="rgb24")
            height, width = rgb.shape[:2]
            scale = min(1.0, 360 / width)
            small = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))))
            grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            faces = self.detector.detectMultiScale(grey, 1.2, 5, minSize=(40, 40))
            readings = [np.full(3, np.nan) for _ in range(3)]
            motion = exposure = np.nan
            if len(faces) == 1:
                x, y, w, h = (int(value / scale) for value in faces[0])
                face = np.array([x + w / 2, y + h / 2, w, h])
                motion = 0.0 if self.previous_face is None else float(
                    np.linalg.norm(face - self.previous_face) / max(w, h)
                )
                self.previous_face = face
                regions = [(0.30, 0.16, 0.70, 0.29), (0.16, 0.51, 0.34, 0.68),
                           (0.66, 0.51, 0.84, 0.68)]
                clipped = []
                for index, (left, top, right, bottom) in enumerate(regions):
                    patch = rgb[y + int(h * top):y + int(h * bottom),
                                x + int(w * left):x + int(w * right)]
                    if patch.size:
                        readings[index] = patch.mean(axis=(0, 1))
                        brightness = patch.mean(axis=2)
                        clipped.append(np.mean((brightness < 20) | (brightness > 240)))
                if clipped:
                    exposure = 100 * float(np.mean(clipped))
            else:
                self.previous_face = None
            self.rows.append((elapsed, *readings, motion, exposure))
        return frame
