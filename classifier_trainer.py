import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt  # Added for tracking curves

DATASET_DIR = "dataset"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL: 3-layer CNN
# ============================================================

class CornerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 1),  # raw logit - sigmoid applied in loss/inference
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# DATA
# ============================================================

def build_dataloaders():
    # EXPANDED TRANSFORMATIONS FOR DRONE INVARIANT ENVIRONMENT
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),  # Added: Drone flight paths rotate perspective completely
        transforms.RandomRotation(30),    # Increased from 15 to 30 degrees
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)), # Added: simulates drone zoom/shifting
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),  # Added: simulates slanted camera viewing angles
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1), # Expanded lighting range
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), value='random'), # Added: simulates dirt/grass obscuring tape parts
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "val"), transform=eval_tf)
    test_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "test"), transform=eval_tf)

    print(f"Class mapping: {train_ds.class_to_idx}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, train_ds.class_to_idx


def compute_pos_weight(train_loader, class_to_idx):
    counts = {0: 0, 1: 0}
    for _, labels in train_loader:
        for l in labels:
            counts[int(l)] += 1
    print(f"Train class counts: {counts}")

    n0, n1 = counts[0], counts[1]
    pos_weight = n0 / max(n1, 1)  
    return torch.tensor([pos_weight], device=DEVICE)


# ============================================================
# TRAIN / EVAL LOOPS
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def evaluate_with_metrics(model, loader):
    model.eval()
    tp = fp = tn = fn = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)

            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).float()

            tp += ((preds == 1) & (labels == 1)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    print("\n--- Test set metrics ---")
    print(f"Confusion matrix: TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Using device: {DEVICE}")

    train_loader, val_loader, test_loader, class_to_idx = build_dataloaders()
    pos_weight = compute_pos_weight(train_loader, class_to_idx)
    print(f"pos_weight for class 1: {pos_weight.item():.3f}")

    model = CornerCNN().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0
    best_state = None

    # Lists to store metrics for plotting
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)

        # Record history data points
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d}/{EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, "corner_cnn_best.pt")
        print(f"\nSaved best model (val_acc={best_val_acc:.3f}) to corner_cnn_best.pt")

    evaluate_with_metrics(model, test_loader)

    # ============================================================
    # PLOTTING THE PERFORMANCE CURVES
    # ============================================================
    epochs_range = range(1, EPOCHS + 1)
    plt.figure(figsize=(12, 5))

    # Plot 1: Loss curves graph panel
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_loss"], label='Train Loss', color='blue', lw=2)
    plt.plot(epochs_range, history["val_loss"], label='Val Loss', color='orange', lw=2)
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # Plot 2: Accuracy curves graph panel
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_acc"], label='Train Accuracy', color='blue', lw=2)
    plt.plot(epochs_range, history["val_acc"], label='Val Accuracy', color='orange', lw=2)
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=300)
    print("\nLoss and Accuracy curves saved as 'loss_curves.png'")
    plt.show()


if __name__ == "__main__":
    main()