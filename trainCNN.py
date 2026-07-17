import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
DATA_DIR    = r"D:\CNN Model\mango.v1i.folder"
NUM_CLASSES = 8
BATCH_SIZE  = 8
NUM_EPOCHS  = 100
LR          = 1e-5
IMG_SIZE    = 224   # try 256 later if needed

_run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
SAVE_PATH = f"outputs/best_model_{_run_id}.pth"
# ─────────────────────────────────────────

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def run_epoch(model, loader, criterion, optimizer, device, is_train):
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, desc="Train" if is_train else "Val  ", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Run ID  : {_run_id}")
    print(f"Save to : {SAVE_PATH}\n")

    # ───── DATA ─────
    train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transform)
    val_dataset   = datasets.ImageFolder(os.path.join(DATA_DIR, "valid"), transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)

    print(f"\nClasses : {train_dataset.classes}")
    print(f"Train   : {len(train_dataset)} images")
    print(f"Val     : {len(val_dataset)} images\n")

    # ───── MODEL ─────
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last block (important)
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace classifier
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, NUM_CLASSES)
    )

    model = model.to(device)

    # Print trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable}/{total}")

    # ───── TRAINING SETUP ─────
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        list(model.fc.parameters()) + list(model.layer4.parameters()),
        lr=LR
    )

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    os.makedirs("outputs", exist_ok=True)
    writer = SummaryWriter(log_dir=f"outputs/runs/{_run_id}")

    best_val_acc = 0.0

    print("=" * 50)
    print("Starting Training")
    print("=" * 50)

    # ───── TRAIN LOOP ─────
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, optimizer, device, False)

        scheduler.step()

        writer.add_scalars("Loss",     {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": train_acc,  "val": val_acc},  epoch)

        print(f"Epoch [{epoch:02d}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc*100:.2f}%  |  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc*100:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✓ Best model saved (Val Acc: {best_val_acc*100:.2f}%)")

    writer.close()

    print(f"\nTraining complete.")
    print(f"Best Val Accuracy: {best_val_acc*100:.2f}%")
    print(f"Model saved to: {SAVE_PATH}")