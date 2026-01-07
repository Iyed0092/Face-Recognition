import os
import sys
import cv2
import torch
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.core.face_mesh import FaceMeshProcessor
from src.core.predictor import EmotionPredictor

MODEL_PATH = "models/checkpoints/best_model.pth"


def main():
    print("Starting NeuroFace-ViT")

    predictor = None
    if os.path.exists(MODEL_PATH):
        try:
            predictor = EmotionPredictor(MODEL_PATH, device="cuda")
            print("model loaded on gpu")
        except Exception as e:
            print("could not load model:", e)
    else:
        print("model not found, running without predictions")

    processor = FaceMeshProcessor(min_detection_confidence=0.5)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("webcam error")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        out = frame.copy()

        results, face_crop, bbox = processor.process(frame)

        emotion = "..."
        score = 0
        color = (200, 200, 200)

        if face_crop is not None and predictor is not None:
            try:
                emotion, score = predictor.predict(face_crop)

                if emotion in ["Happy", "Surprise"]:
                    color = (0, 255, 0)
                elif emotion in ["Angry", "Disgust", "Fear"]:
                    color = (0, 0, 255)
                elif emotion == "Sad":
                    color = (255, 0, 0)
                else:
                    color = (255, 255, 0)
            except:
                pass

        out = processor.draw_mesh(out, results)

        if bbox:
            x1, y1, x2, y2 = bbox
            l = 30
            t = 2

            cv2.line(out, (x1, y1), (x1 + l, y1), color, t)
            cv2.line(out, (x1, y1), (x1, y1 + l), color, t)
            cv2.line(out, (x2, y1), (x2 - l, y1), color, t)
            cv2.line(out, (x2, y1), (x2, y1 + l), color, t)
            cv2.line(out, (x1, y2), (x1 + l, y2), color, t)
            cv2.line(out, (x1, y2), (x1, y2 - l), color, t)
            cv2.line(out, (x2, y2), (x2 - l, y2), color, t)
            cv2.line(out, (x2, y2), (x2, y2 - l), color, t)

            if y1 - 40 > 0:
                sub = out[y1 - 40:y1, x1:x2]
                overlay = np.zeros(sub.shape, dtype=np.uint8)
                out[y1 - 40:y1, x1:x2] = cv2.addWeighted(sub, 0.5, overlay, 0.5, 1)

            txt = f"{emotion} {int(score * 100)}%"
            cv2.putText(out, txt, (x1 + 10, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        now = time.time()
        fps = 1 / (now - prev_time) if prev_time else 0
        prev_time = now

        cv2.putText(out, f"FPS: {int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if torch.cuda.is_available():
            cv2.putText(out, "GPU ON", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        cv2.imshow("NeuroFace-ViT", out)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
