# 🦋 Butterfly Species Classifier

EfficientNet-B3 fine-tuned to classify **10 butterfly species** from images,
with optional segmentation-mask background removal for maximum accuracy.

## Species
| ID  | Scientific Name          | Common Name               |
|-----|--------------------------|---------------------------|
| 001 | Danaus plexippus         | Monarch                   |
| 002 | Heliconius charitonius   | Zebra Longwing            |
| 003 | Heliconius erato         | Crimson-patched Longwing  |
| 004 | Junonia coenia           | Common Buckeye            |
| 005 | Lycaena phlaeas          | American Copper           |
| 006 | Nymphalis antiopa        | Mourning Cloak            |
| 007 | Papilio cresphontes      | Giant Swallowtail         |
| 008 | Pieris rapae             | Cabbage White             |
| 009 | Vanessa atalanta         | Red Admiral               |
| 010 | Vanessa cardui           | Painted Lady              |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Dataset Structure

```
dataset/
├── images/
│   ├── 001/   ← Monarch images (55-120 .jpg/.png files)
│   ├── 002/
│   │   └── ...
│   └── 010/
├── segmentations/     ← optional but improves accuracy
│   ├── 001/   ← binary masks (same filename as images)
│   └── ...
└── descriptions/
    ├── 001.txt
    └── ...
```

### If your data isn't organised yet, run:

```bash
python prepare_dataset.py \
    --raw_images ./my_raw_images \
    --raw_segs   ./my_raw_masks \
    --out_dir    ./dataset
```

The script auto-detects species from folder names (e.g. "Monarch", "001", "monarch").

---

## Training

```bash
# Recommended full run
python train.py \
    --data_dir   ./dataset \
    --output_dir ./output \
    --epochs     50 \
    --batch_size 32 \
    --lr         1e-4 \
    --patience   10
```

### What happens during training:

| Stage | Epochs | What's trained | LR |
|-------|--------|----------------|----|
| Warm-up | 5 | Classifier head only | 1e-3 (OneCycleLR) |
| Fine-tune | up to 50 | Full network | Backbone: 1e-5, Head: 1e-4 (CosineAnnealing) |

### Outputs saved to `./output/`:
- `best_model.pth`       — best checkpoint (by val loss)
- `class_map.json`       — class index mappings
- `training_curves.png`  — loss & accuracy plots
- `confusion_matrix.png` — per-class confusion matrix
- `history.json`         — raw training numbers

---

## Inference

```bash
# Predict a single image (top-3 predictions)
python predict.py \
    --image      ./my_butterfly.jpg \
    --checkpoint ./output/best_model.pth \
    --topk       3

# With segmentation mask
python predict.py \
    --image      ./my_butterfly.jpg \
    --checkpoint ./output/best_model.pth \
    --seg_mask   ./my_butterfly_mask.png
```

---

## Design Decisions (for best accuracy)

| Decision | Choice | Reason |
|----------|--------|--------|
| Architecture | EfficientNet-B3 | Best accuracy/size trade-off; ImageNet pre-trained |
| Input size | 300×300 | Native EfficientNet-B3 resolution |
| Two-stage training | Warm-up → full fine-tune | Prevents early destruction of pretrained features |
| Differential LR | Backbone 10× lower than head | Backbone features are already good; head needs faster adaptation |
| Class imbalance | WeightedRandomSampler | Ensures all 10 species seen equally per epoch |
| Regularisation | Label smoothing 0.1 + Dropout + RandomErasing | Reduces overfitting on small dataset (55-120 imgs/class) |
| Background removal | Segmentation mask → white bg | Forces model to focus on butterfly, not habitat |
| Augmentation | Flip, rotate, colour jitter, affine, erasing | Critical for small datasets |
| Loss | CrossEntropyLoss(label_smoothing=0.1) | Improves calibration |
| Optimiser | AdamW + weight decay 1e-4 | Better generalisation than Adam |
| Scheduler | OneCycleLR (stage 1) → CosineAnnealing (stage 2) | Smooth convergence |
| Early stopping | Patience 10 | Prevents over-training |

---

## Expected Performance

With 55–120 images per class and segmentation masks:
- **Val accuracy ~88–94%** is typically achievable
- The hardest confusions are usually between the two *Heliconius* species
  and between *Vanessa atalanta* / *Vanessa cardui*
