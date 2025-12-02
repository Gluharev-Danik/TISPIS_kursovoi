import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import models
from torchvision.datasets import ImageFolder
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np

DATA_DIR = "processed_dataset"
BATCH_SIZE = 16
NUM_EPOCHS = 20
IMAGE_SIZE = 224
VAL_SPLIT = 0.2
TEST_SPLIT = 0.2
RANDOM_SEED = 42
MODEL_SAVE_PATH = "sobriety_model.pth"

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

val_test_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, torch.tensor(label, dtype=torch.float32)

all_data = ImageFolder(DATA_DIR)
all_paths = [path for path, _ in all_data.samples]
all_labels = [label for _, label in all_data.samples]

combined = list(zip(all_paths, all_labels))
random.seed(RANDOM_SEED)
random.shuffle(combined)

paths, labels = zip(*combined)
paths, labels = list(paths), list(labels)

total_size = len(paths)
test_size = int(total_size * TEST_SPLIT)
val_size = int(total_size * VAL_SPLIT)
train_size = total_size - val_size - test_size

train_paths = paths[:train_size]
train_labels = labels[:train_size]
val_paths = paths[train_size:train_size + val_size]
val_labels = labels[train_size:train_size + val_size]
test_paths = paths[train_size + val_size:]
test_labels = labels[train_size + val_size:]

train_dataset = CustomDataset(train_paths, train_labels, transform=train_transform)
val_dataset = CustomDataset(val_paths, val_labels, transform=val_test_transform)
test_dataset = CustomDataset(test_paths, test_labels, transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

class SobrietyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.resnet50(pretrained=True)
        self.base.fc = nn.Linear(self.base.fc.in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.base(x))

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device).unsqueeze(1)
        y_pred = model(x) > 0.5
        total_correct += (y_pred == y).sum().item()
        total += y.size(0)
    return total_correct / total

def train(model, train_loader, val_loader, device):
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.BCELoss()
    model.to(device)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Training"):
            x, y = x.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch + 1}: Loss={running_loss / len(train_loader):.4f}, Val Accuracy={val_acc:.4f}")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs = []
    for x, _ in loader:
        x = x.to(device)
        probs = model(x)
        all_probs.extend(probs.squeeze().detach().cpu().numpy())
    return np.array(all_probs)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = SobrietyModel()
    train(model, train_loader, val_loader, device)
    test_acc = evaluate(model, test_loader, device)
    print(f"Test Accuracy: {test_acc:.4f}")

    probs = predict(model, test_loader, device)
    print("Predicted sobriety probability (%):", [round(p * 100, 2) for p in probs])

if __name__ == "__main__":
    main()
