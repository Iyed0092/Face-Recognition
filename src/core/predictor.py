import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from src.modeling.vit_arch import ViTEmotionModel


class EmotionPredictor:
    def __init__(self, model_path, device="cuda"):
        if torch.cuda.is_available():
            self.device = torch.device(device)
        else:
            self.device = torch.device("cpu")

        self.model = ViTEmotionModel(num_classes=7, pretrained=False)

        weights = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        self.model.eval()

        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        self.labels = [
            "Angry", "Disgust", "Fear",
            "Happy", "Sad", "Surprise", "Neutral"
        ]

    def predict(self, img):
        if type(img) == np.ndarray:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)

        x = self.tf(img)
        x = x.unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x)
            probs = torch.softmax(out, dim=1)
            val, idx = torch.max(probs, 1)

        return self.labels[idx.item()], val.item()
