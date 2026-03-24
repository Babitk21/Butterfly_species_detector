"""
Butterfly Species Inference
============================
Predict species from a single image using a trained checkpoint.

Usage:
    python predict.py --image 0010001.jpg --checkpoint output/best_model.pth
    python predict.py --image 0010001.jpg --checkpoint output/best_model.pth --seg_dir ./leedsbutterfly/segmentations --topk 3
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np

IMAGE_SIZE = 300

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


def build_model(num_classes):
    model = models.efficientnet_b3(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),
    )
    return model


def find_seg_mask(img_path: Path, seg_dir: Path):
    stem = img_path.stem
    for suffix in ["_seg0", "_seg1", ""]:
        for ext in [".png", ".jpg", ".bmp"]:
            p = seg_dir / f"{stem}{suffix}{ext}"
            if p.exists():
                return p
    return None


def predict(image_path, checkpoint_path, topk=3, seg_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_path = Path(image_path)

    ckpt         = torch.load(checkpoint_path, map_location=device)
    class_names  = ckpt["class_names"]
    class_to_idx = ckpt["class_to_idx"]

    model = build_model(len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Load image
    image = Image.open(img_path).convert("RGB")

    # Apply segmentation mask if seg_dir provided
    if seg_dir:
        seg_dir = Path(seg_dir)
        mask_p  = find_seg_mask(img_path, seg_dir)
        if mask_p:
            mask     = np.array(Image.open(mask_p).convert("L"))
            mask_bin = (mask > 127).astype(np.uint8) * 255
            mask_img = Image.fromarray(mask_bin).resize(image.size, Image.NEAREST)
            bg       = Image.new("RGB", image.size, (255, 255, 255))
            image    = Image.composite(image, bg, mask_img)
            print("[INFO] Segmentation mask applied.")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]

    topk_probs, topk_idxs = torch.topk(probs, k=min(topk, len(class_names)))

    # Reverse-lookup for scientific name
    idx_to_folder = {v: k for k, v in class_to_idx.items()}

    print(f"\n{'─'*58}")
    print(f"  Image: {img_path.name}")
    print(f"{'─'*58}")
    for rank, (prob, idx) in enumerate(zip(topk_probs, topk_idxs), 1):
        i        = idx.item()
        common   = class_names[i]
        folder   = idx_to_folder.get(i, "???")
        sci      = SPECIES_MAP.get(folder, ("?",))[0]
        bar      = "█" * int(prob.item() * 30)
        print(f"  #{rank}  {common:<28} {sci:<28}  {prob.item()*100:5.1f}%  {bar}")
    print(f"{'─'*58}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",      required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--topk",       type=int, default=3)
    parser.add_argument("--seg_dir",    default=None,
                        help="Path to segmentations/ folder (optional)")
    args = parser.parse_args()
    predict(args.image, args.checkpoint, args.topk, args.seg_dir)