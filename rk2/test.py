import argparse
from typing import Tuple, List
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torchvision import transforms, models
import os

DEVICE = "cpu"


class TestImageDataset(Dataset):
    def __init__(self, images_dir: str, transform=None):
        self.images_dir = images_dir
        self.transform = transform

        self.filenames = sorted(
            [f for f in os.listdir(images_dir) if f.endswith(".jpg")]
        )

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        filename = self.filenames[index]
        img_path = os.path.join(self.images_dir, filename)

        with Image.open(img_path) as img:
            img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, filename



def build_model(num_classes: int) -> torch.nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, num_classes)
    return model


def main():
    if torch.cuda.is_available():
        global DEVICE
        DEVICE = "cuda"

    parser = argparse.ArgumentParser(
        description=(
            "Run inference on test images. "
            "Argument: directory that contains 'test' subdirectory with *.jpg images."
        )
    )
    parser.add_argument(
        "test_path",
        default=".",
        type=str,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.pth",
        help="Path to trained model weights (must match train.py).",
    )
    args = parser.parse_args()

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    dataset = TestImageDataset(args.test_path+'/test', transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = build_model(50)
    state_dict = torch.load(args.model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    all_filenames: List[str] = list()
    all_preds: List[int] = list()

    with torch.no_grad():
        for images, filenames in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy().tolist()

            all_filenames.extend(filenames)
            all_preds.extend(preds)

    df_out = pd.DataFrame({"filenames": all_filenames, "label": all_preds})
    df_out.to_csv("labels_test.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()


