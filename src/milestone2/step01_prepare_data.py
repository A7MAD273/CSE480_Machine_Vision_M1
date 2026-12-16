"""STEP 01 - Prepare the images and masks for Milestone 2.

What this step does:
  1. Reads the same 7,349 images and the same TRAIN / VAL / TEST split files as Milestone 1.
  2. Resizes every image to 256 x 256 (bilinear) and every trimap mask to 256 x 256
     (nearest neighbour, so the mask keeps only the values 0, 1, 2).
  3. Saves both as two .npy files in data/cache/ so later steps never decode JPEGs again.
  4. Defines the PyTorch datasets that the other steps use.

Run:  python -m src.milestone2.step01_prepare_data
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2

from src import config

# ---------------- values we chose ----------------
SEED = 42                  # same seed as Milestone 1
CACHE_SIZE = 256           # size of the saved images and masks (the spec asks 256 for segmentation)
CROP_SIZE = 224            # input size of the ImageNet classifiers
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGES_FILE = config.CACHE_DIR / "m2_images_256.npy"
MASKS_FILE = config.CACHE_DIR / "m2_masks_256.npy"
M2_DIR = config.ROOT / "results" / "milestone2"     # every Milestone 2 output goes here
M2_TABLES = M2_DIR / "tables"                       # Tables 2.1 - 2.5 (CSV)
M2_FIGURES = M2_DIR / "figures"                     # Milestone 2 figures (PNG)
WEIGHTS_DIR = config.DATA_DIR / "weights"            # trained weights (large, not committed)
M2_TABLES.mkdir(parents=True, exist_ok=True)
M2_FIGURES.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

N_CLASSES = 37
MASK_NAMES = ["pet", "background", "border"]         # trimap 1, 2, 3 -> class 0, 1, 2


def load_index():
    """The dataset table of Milestone 1 (image_id, image_name, label, split, ...)."""
    return pd.read_csv(config.DATA_DIR / "dataset_index.csv")


def split_ids(split):
    """'train' / 'val' / 'test' -> array of image ids (the fixed Milestone 1 split files)."""
    return np.load(config.SPLITS_DIR / f"{split}_indices.npy")


def build_cache():
    """Resize all images and trimaps once and save them as two .npy files."""
    if IMAGES_FILE.exists() and MASKS_FILE.exists():
        print("cache already exists:", IMAGES_FILE.name, MASKS_FILE.name)
        return
    df = load_index()
    root = config.dataset_path()
    n = len(df)
    images = np.zeros((n, CACHE_SIZE, CACHE_SIZE, 3), dtype=np.uint8)
    masks = np.zeros((n, CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)
    for i, name in enumerate(df["image_name"]):
        img = Image.open(root / "images" / f"{name}.jpg").convert("RGB")
        images[i] = np.asarray(img.resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR))
        tri = Image.open(root / "annotations" / "trimaps" / f"{name}.png")
        masks[i] = np.asarray(tri.resize((CACHE_SIZE, CACHE_SIZE), Image.NEAREST)) - 1
        if i % 1000 == 0:
            print(f"  {i}/{n}")
    np.save(IMAGES_FILE, images)
    np.save(MASKS_FILE, masks)
    print("saved", images.shape, masks.shape)


def load_cache():
    """Open the two cache files without reading them fully into memory."""
    return np.load(IMAGES_FILE, mmap_mode="r"), np.load(MASKS_FILE, mmap_mode="r")


def classifier_transforms(train, min_crop_scale=0.6):
    """Training: random crop + flip (augmentation). VAL / TEST: centre crop only."""
    if train:
        steps = [v2.RandomResizedCrop(CROP_SIZE, scale=(min_crop_scale, 1.0), antialias=True),
                 v2.RandomHorizontalFlip()]
    else:
        steps = [v2.CenterCrop(CROP_SIZE)]
    return v2.Compose(steps + [v2.ToDtype(torch.float32, scale=True),
                               v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class PetClassification(torch.utils.data.Dataset):
    """Returns (image tensor 3x224x224, breed label 0..36) for one split."""

    def __init__(self, split, train=False, min_crop_scale=0.6):
        self.ids = split_ids(split)
        self.labels = load_index()["label"].to_numpy()[self.ids]
        self.images, _ = load_cache()
        self.transform = classifier_transforms(train, min_crop_scale)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = torch.from_numpy(np.array(self.images[self.ids[i]])).permute(2, 0, 1)  # HWC -> CHW
        return self.transform(img), int(self.labels[i])


class PetSegmentation(torch.utils.data.Dataset):
    """Returns (image tensor 3x256x256, mask 256x256 with values 0 pet / 1 background / 2 border)."""

    def __init__(self, split, train=False):
        self.ids = split_ids(split)
        self.images, self.masks = load_cache()
        self.train = train
        self.normalize = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = torch.from_numpy(np.array(self.images[self.ids[i]])).permute(2, 0, 1).float() / 255
        mask = torch.from_numpy(np.array(self.masks[self.ids[i]])).long()
        if self.train and torch.rand(1).item() < 0.5:          # same flip for image and mask
            img, mask = img.flip(-1), mask.flip(-1)
        return self.normalize(img), mask


def main():
    build_cache()
    for s in ["train", "val", "test"]:
        print(s, len(split_ids(s)), "images")
    images, masks = load_cache()
    print("pixel share of pet / background / border:",
          np.round(np.bincount(masks[::20].ravel(), minlength=3) / masks[::20].size, 3))


if __name__ == "__main__":
    main()
