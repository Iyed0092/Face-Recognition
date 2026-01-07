import torch
import torch.nn as nn
import timm


class ViTEmotionModel(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()

        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0
        )

        self.fc1 = nn.Linear(768, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.vit(x)
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    m = ViTEmotionModel()
    x = torch.randn(1, 3, 224, 224)
    y = m(x)
    print(y.shape)
