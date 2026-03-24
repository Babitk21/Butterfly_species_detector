"""
Butterfly Species Classifier — EfficientNet-B3 Fine-tuning Pipeline
====================================================================
10 species | GPU-accelerated | Segmentation-aware | Best-accuracy mode

Actual dataset structure (Leeds Butterfly Dataset layout):
    leedsbutterfly/
        images/
            0010001.jpg   ← digits 1-3 = class (001), digits 4-7 = image id
            0010002.jpg
            0020001.jpg   ← class 002
            ...
        segmentations/
            0010001_seg0.png
            0010002_seg0.png
            ...
        descriptions/
            001.txt ... 010.txt

Usage:
    python train.py --data_dir ./leedsbutterfly --epochs 50 --batch_size 32
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

SPECIES_MAP = {
    "001": ("Danaus plexippus",       "Monarch"),
    "002": ("Heliconius charitonius", "Zebra Longwing"),
    "003": ("Heliconius erato",       "Crimson-patched Longwing"),
    "004": ("Junonia coenia",         "Common Buckeye"),
    "005": ("Lycaena phlaeas",        "American Copper"),
    "006": ("Nymphalis antiopa",      "Mourning Cloak"),
    "007": ("Papilio cresphontes",    "Giant Swallowtail"),
    "008": ("Pieris rapae",           "Cabbage White"),
    "009": ("Vanessa atalanta",       "Red Admiral"),
    "010": ("Vanessa cardui",         "Painted Lady"),
}

IMAGE_SIZE  = 300   # EfficientNet-B3 native resolution
NUM_CLASSES = 10
SEED        = 42
VALID_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# FILENAME PARSING
# Format: CCCNNNN.ext  e.g. 0010001.png → class "001", image id "0001"
# positions [0:3] = class key, positions [3:7] = image id
# e.g. "0010001" → stem[0:3] = "001"
# ─────────────────────────────────────────────────────────────────────────────

def parse_class_from_filename(filename: str) -> str | None:
    """Return 3-digit class key from a 7-digit Leeds-style filename."""
    stem = Path(filename).stem.split("_")[0]  # strip _seg0 suffix
    if len(stem) == 7 and stem.isdigit():
        return stem[0:3]                       # e.g. "0010001" → "001"
    return None


def find_seg_mask(img_path: Path, seg_dir: Path) -> Path | None:
    """
    Map image path → segmentation mask path.
    Tries <stem>_seg0.png, <stem>_seg1.png, <stem>.png etc.
    """
    stem = img_path.stem   # e.g. "0010001"
    for suffix in ["_seg0", "_seg1", ""]:
        for ext in [".png", ".jpg", ".bmp"]:
            p = seg_dir / f"{stem}{suffix}{ext}"
            if p.exists():
                return p
    return None


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class ButterflyDataset(Dataset):
    def __init__(self, samples, transform=None,
                 seg_dir=None, apply_segmentation=True):
        self.samples            = samples          # list of (path_str, label_int)
        self.transform          = transform
        self.seg_dir            = Path(seg_dir) if seg_dir else None
        self.apply_segmentation = apply_segmentation

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img_path        = Path(img_path)
        image           = Image.open(img_path).convert("RGB")

        # Background removal via binary mask
        if self.apply_segmentation and self.seg_dir is not None:
            mask_p = find_seg_mask(img_path, self.seg_dir)
            if mask_p is not None:
                mask     = np.array(Image.open(mask_p).convert("L"))
                mask_bin = (mask > 127).astype(np.uint8) * 255
                mask_img = Image.fromarray(mask_bin).resize(
                    image.size, Image.NEAREST)
                bg    = Image.new("RGB", image.size, (255, 255, 255))
                image = Image.composite(image, bg, mask_img)

        if self.transform:
            image = self.transform(image)

        return image, label


# ─────────────────────────────────────────────────────────────────────────────
# DATA COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def collect_samples(img_dir: Path):
    """
    Scan the flat images/ directory.
    Returns (samples, class_to_idx) where samples = [(path_str, label_int), ...]
    """
    class_keys   = sorted(SPECIES_MAP.keys())      # ["001", ..., "010"]
    class_to_idx = {k: i for i, k in enumerate(class_keys)}

    samples, skipped = [], 0
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in VALID_EXTS:
            continue
        cls = parse_class_from_filename(p.name)
        if cls is None or cls not in class_to_idx:
            skipped += 1
            continue
        samples.append((str(p), class_to_idx[cls]))

    if skipped:
        print(f"[WARN] Skipped {skipped} files with unrecognised names.")
    return samples, class_to_idx


def build_weighted_sampler(samples):
    labels       = [s[1] for s in samples]
    counts       = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    weights      = np.where(counts > 0, 1.0 / counts, 0.0)
    s_weights    = [weights[l] for l in labels]
    return WeightedRandomSampler(s_weights, len(s_weights), replacement=True)


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms(phase: str):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if phase == "train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, shear=10, scale=(0.85, 1.15)),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, dropout: float = 0.4) -> nn.Module:
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(512, num_classes),
    )
    return model


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=8, delta=1e-4):
        self.patience  = patience
        self.delta     = delta
        self.best      = None
        self.counter   = 0
        self.triggered = False

    def step(self, val_loss):
        if self.best is None or val_loss < self.best - self.delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda"):
            out  = model(images)
            loss = criterion(out, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        n          += images.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels  = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast(device_type="cuda"):
            out  = model(images)
            loss = criterion(out, labels)
        total_loss += loss.item() * images.size(0)
        preds       = out.argmax(1)
        correct    += (preds == labels).sum().item()
        n          += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / n, correct / n, all_preds, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def save_curves(history, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(history["train_loss"]) + 1)
    ax1.plot(ep, history["train_loss"], label="Train"); ax1.plot(ep, history["val_loss"], label="Val")
    ax1.set_title("Loss"); ax1.legend()
    ax2.plot(ep, history["train_acc"],  label="Train"); ax2.plot(ep, history["val_acc"],  label="Val")
    ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150); plt.close()


def save_cm(preds, labels, names, out_dir):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    torch.manual_seed(SEED); np.random.seed(SEED)

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(args.data_dir)
    img_dir   = data_root / "images"
    seg_dir   = data_root / "segmentations"
    seg_dir   = seg_dir if seg_dir.exists() else None

    assert img_dir.exists(), f"Images folder not found: {img_dir}"
    print(f"[INFO] Device        : {device}")
    print(f"[INFO] Images        : {img_dir}")
    print(f"[INFO] Segmentations : {seg_dir or 'disabled'}")

    # Collect & report
    samples, class_to_idx = collect_samples(img_dir)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names  = [SPECIES_MAP[idx_to_class[i]][1] for i in range(NUM_CLASSES)]
    labels_all   = [s[1] for s in samples]
    counts       = np.bincount(labels_all, minlength=NUM_CLASSES)

    print(f"\n[INFO] Total: {len(samples)} images across {NUM_CLASSES} classes")
    for i, name in enumerate(class_names):
        print(f"         {idx_to_class[i]}  {name:<28}  {counts[i]:3d} images")

    with open(out_dir / "class_map.json", "w") as f:
        json.dump({"class_to_idx": class_to_idx,
                   "idx_to_name": {str(i): class_names[i]
                                   for i in range(NUM_CLASSES)}}, f, indent=2)

    # Split
    train_s, val_s = train_test_split(
        samples, test_size=0.2, random_state=SEED, stratify=labels_all)
    print(f"\n[INFO] Train: {len(train_s)}   Val: {len(val_s)}")

    # Loaders
    train_ds = ButterflyDataset(train_s, get_transforms("train"),
                                seg_dir, apply_segmentation=True)
    val_ds   = ButterflyDataset(val_s,   get_transforms("val"),
                                seg_dir, apply_segmentation=True)
    train_loader = DataLoader(train_ds, args.batch_size,
                              sampler=build_weighted_sampler(train_s),
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model     = build_model(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = torch.amp.GradScaler()
    history   = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val  = float("inf")
    stopper   = EarlyStopping(patience=args.patience)

    # ── Stage 1: warm-up head ────────────────────────────────────────────────
    print("\n[STAGE 1] Warming up classifier head (backbone frozen) …")
    freeze_backbone(model)
    opt1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                       lr=1e-3, weight_decay=1e-4)
    sch1 = optim.lr_scheduler.OneCycleLR(opt1, max_lr=1e-3,
                                          steps_per_epoch=len(train_loader),
                                          epochs=5)
    for ep in range(1, 6):
        tl, ta       = train_one_epoch(model, train_loader, criterion, opt1, scaler, device)
        vl, va, _, _ = evaluate(model, val_loader, criterion, device)
        sch1.step()
        print(f"  Epoch {ep:02d} | Train {ta:.3f}/{tl:.4f}  Val {va:.3f}/{vl:.4f}")

    # ── Stage 2: full fine-tune ──────────────────────────────────────────────
    print("\n[STAGE 2] Full fine-tuning (differential LRs) …")
    unfreeze_all(model)
    opt2 = optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "classifier" not in n],
         "lr": args.lr / 10},
        {"params": [p for n, p in model.named_parameters() if "classifier" in n],
         "lr": args.lr},
    ], weight_decay=1e-4)
    sch2 = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs, eta_min=1e-6)

    for ep in range(1, args.epochs + 1):
        t0             = time.time()
        tl, ta         = train_one_epoch(model, train_loader, criterion, opt2, scaler, device)
        vl, va, vp, vt = evaluate(model, val_loader, criterion, device)
        sch2.step()

        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_acc"].append(ta);  history["val_acc"].append(va)

        saved = ""
        if vl < best_val:
            best_val = vl
            torch.save({"epoch": ep, "model_state": model.state_dict(),
                        "class_to_idx": class_to_idx, "class_names": class_names,
                        "val_acc": va, "val_loss": vl},
                       out_dir / "best_model.pth")
            saved = "  ← saved"

        print(f"  Epoch {ep:03d}/{args.epochs} | "
              f"Train {ta:.3f}/{tl:.4f}  Val {va:.3f}/{vl:.4f} | "
              f"{time.time()-t0:.1f}s{saved}")

        stopper.step(vl)
        if stopper.triggered:
            print(f"[INFO] Early stopping at epoch {ep}.")
            break

    # ── Final report ─────────────────────────────────────────────────────────
    ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _, acc, preds, true = evaluate(model, val_loader, criterion, device)

    print(f"\n{'═'*60}")
    print(f"  Best Val Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"{'═'*60}\n")
    print(classification_report(true, preds, target_names=class_names))

    save_curves(history, out_dir)
    save_cm(preds, true, class_names, out_dir)
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[INFO] All outputs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="./leedsbutterfly")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--patience",   type=int,   default=10)
    main(parser.parse_args())