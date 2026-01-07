import cv2
import mediapipe as mp
import numpy as np


class FaceMeshProcessor:
    def __init__(self, min_detection_confidence=0.5):
        self.fm = mp.solutions.face_mesh
        self.mesh = self.fm.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence
        )

        self.draw = mp.solutions.drawing_utils

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        res = self.mesh.process(rgb)

        rgb.flags.writeable = True
        face_crop = None
        bbox = None

        if res.multi_face_landmarks:
            face = res.multi_face_landmarks[0]
            h, w, _ = frame.shape

            xs = [p.x for p in face.landmark]
            ys = [p.y for p in face.landmark]

            x1 = int(min(xs) * w)
            y1 = int(min(ys) * h)
            x2 = int(max(xs) * w)
            y2 = int(max(ys) * h)

            px = int((x2 - x1) * 0.2)
            py = int((y2 - y1) * 0.2)

            x1 = max(0, x1 - px)
            y1 = max(0, y1 - py)
            x2 = min(w, x2 + px)
            y2 = min(h, y2 + py)

            bbox = (x1, y1, x2, y2)

            if x2 > x1 and y2 > y1:
                face_crop = frame[y1:y2, x1:x2]

        return res, face_crop, bbox

    def draw_mesh(self, frame, res):
        if res.multi_face_landmarks:
            for face in res.multi_face_landmarks:
                self.draw.draw_landmarks(
                    frame,
                    face,
                    self.fm.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.draw.DrawingSpec(
                        color=(0, 255, 0),
                        thickness=1,
                        circle_radius=1
                    )
                )
        return frame
