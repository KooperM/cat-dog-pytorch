from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Training hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 10
DROPOUT = 0.5
WEIGHT_DECAY = 0.0
IMAGE_SIZE = 128
HIDDEN_UNITS = 128

# Local files and runtime settings
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dog-cat-full-dataset" / "data"
MODEL_PATH = ROOT / "models" / "classifier.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def image_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])


def build_model(size, hidden_units, dropout):
    # Each of the three pooling layers halves the image dimensions.
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * (size // 8) ** 2, hidden_units),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_units, 2),
    )


def main():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError("Run python download_data.py or set DATA_DIR in main.py")
    transform = image_transform(IMAGE_SIZE)
    train = datasets.ImageFolder(DATA_DIR / "train", transform=transform)
    test = datasets.ImageFolder(DATA_DIR / "test", transform=transform)
    if len(train.classes) != 2 or train.classes != test.classes:
        raise ValueError("Use the same two class folder names in train and test.")

    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE)
    model = build_model(IMAGE_SIZE, HIDDEN_UNITS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_fn = nn.CrossEntropyLoss()

    print(f"Device: {DEVICE} | Classes: {train.classes}")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {total_loss / len(train):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            predictions = model(images.to(DEVICE)).argmax(dim=1)
            correct += (predictions.cpu() == labels).sum().item()
    print(f"Test accuracy: {correct / len(test):.2%}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": train.classes,
        "image_size": IMAGE_SIZE,
        "hidden_units": HIDDEN_UNITS,
        "dropout": DROPOUT,
    }, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
