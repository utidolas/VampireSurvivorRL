"""
Creates valid/ split from train/ images in-place.
Run once: python data/make_split.py
"""
import random, shutil
from pathlib import Path

DATASET = Path(__file__).parent / "VampireSurvivor.yolov8"
TRAIN_IMG = DATASET / "train" / "images"
TRAIN_LBL = DATASET / "train" / "labels"
VALID_IMG  = DATASET / "valid" / "images"
VALID_LBL  = DATASET / "valid" / "labels"

VAL_RATIO = 0.20
SEED      = 42

def main():
    images = sorted(TRAIN_IMG.glob("*.png")) + sorted(TRAIN_IMG.glob("*.jpg"))
    random.seed(SEED)
    random.shuffle(images)
    n_val = max(1, int(len(images) * VAL_RATIO))
    val_images = images[:n_val]

    VALID_IMG.mkdir(parents=True, exist_ok=True)
    VALID_LBL.mkdir(parents=True, exist_ok=True)

    moved = 0
    missing_labels = []
    for img in val_images:
        lbl = TRAIN_LBL / (img.stem + ".txt")
        if not lbl.exists():
            missing_labels.append(img.name)
            continue
        shutil.move(str(img), VALID_IMG / img.name)
        shutil.move(str(lbl), VALID_LBL / lbl.name)
        moved += 1

    print(f"Moved {moved} images to valid/")
    print(f"Train remaining: {len(list(TRAIN_IMG.iterdir()))}")
    if missing_labels:
        print(f"WARNING: {len(missing_labels)} images had no label file — left in train")

if __name__ == "__main__":
    main()
