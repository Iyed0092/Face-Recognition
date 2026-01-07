import os
import sys
import torch
import yaml
import multiprocessing
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.modeling.vit_arch import ViTEmotionModel
from src.utils.dataset import EmotionDataset
from src.utils.transforms import get_train_transforms, get_val_transforms
from src.modeling.trainer import train_model


def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    train_tf = get_train_transforms()
    val_tf = get_val_transforms()

    data_root = config["paths"]["raw_data"]
    train_path = os.path.join(data_root, "train")
    test_path = os.path.join(data_root, "test")

    train_data = EmotionDataset(train_path, transform=train_tf)
    val_data = EmotionDataset(test_path, transform=val_tf)

    train_loader = DataLoader(
        train_data,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = ViTEmotionModel(num_classes=7, pretrained=True)
    model = model.to(device)

    train_model(
        model,
        train_loader,
        val_loader,
        device=device,
        epochs=15,
        lr=float(config["model"]["learning_rate"]),
        save_path=config["paths"]["checkpoint_dir"]
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
