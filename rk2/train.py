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


DEVICE = "cpu"
EPOCHS = 20

class CsvImageDataset(Dataset):
    def __init__(self, images_path: str, csv_path: str, transform=None):
        self.images_path = images_path
        self.transform = transform

        data = pd.read_csv(csv_path)

        self.filenames: List[str] = data['filenames'].astype(str).tolist()
        self.labels: List[int] = data['label'].astype(int).tolist()
        self.classes_count = int(max(self.labels))+1

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        filename = self.filenames[index]
        label = self.labels[index]
        path = self.images_path+'/'+filename

        with Image.open(path) as img:
            img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, label

def get_loaders(data_path: str, labels_path: str) -> Tuple[DataLoader, DataLoader, int]:
    # Статистика ImageNet 
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            # Применяем аугментацию
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            # Нормализуем датасет по ImageNet
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            # Просто нормализуем, без аугментации
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    dataset = CsvImageDataset(data_path, labels_path)
    classes_count = dataset.classes_count
    val_size = int(len(dataset) * 0.2)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Устанавливаем трансформации
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader, classes_count


def train(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    model.train()

    sum_loss = 0.0
    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        # Обновляем веса
        optimizer.step()
        sum_loss += loss.item() * images.size(0)

    # Считаем средний loss
    return sum_loss / len(loader.dataset)


def get_metrics(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> float:
    model.eval()
    sum_loss = 0.0
    all_preds: List[int] = list()
    all_targets: List[int] = list()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            sum_loss += loss.item() * images.size(0)

            # Получаем класс
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

    # Считаем средний loss
    val_loss = sum_loss / len(loader.dataset)
    # Считаем F1-скор по каждому классу и берем среднее
    f1 = f1_score(all_targets, all_preds, average="macro")

    return val_loss, f1


def main():
    if torch.cuda.is_available():
        global DEVICE
        DEVICE = "cuda"

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path",
        type=str,
        default="data",
    )
    parser.add_argument(
        "--labels-path",
        type=str,
        default="labels.csv",
    )
    args = parser.parse_args()

    train_loader, val_loader, classes_count = get_loaders(
        args.data_path,
        args.labels_path,
    )

    # Загружаем предобученную модель
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, classes_count)
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        # Используем L2-регуляризацию
        weight_decay=1e-4,
    )

    max_f1 = -np.inf
    max_state_dict = None

    for epoch in range(EPOCHS):
        train_loss = train(model, train_loader, criterion, optimizer)
        val_loss, val_f1 = get_metrics(model, val_loader, criterion)

        print(
            f"epoch {epoch+1}/{EPOCHS}",
            f"train loss: {train_loss:.4f}",
            f"validation loss: {val_loss:.4f}",
            f"f1 score: {val_f1:.4f}",
        )
        print()

        if val_f1 > max_f1:
            max_f1 = val_f1
            max_state_dict = model.state_dict()
            torch.save(max_state_dict, "model.pth")
            print(f"saved model with F1={max_f1:.9f}")

    print(f"best score: {max_f1:.9f}")


if __name__ == "__main__":
    main()


