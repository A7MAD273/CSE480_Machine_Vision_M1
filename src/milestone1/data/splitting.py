"""STAGE 0 - stratified TRAIN / VAL split of the official trainval set.

What this file does
-------------------
The Oxford-IIIT Pet dataset comes with two official parts: "trainval" and "test".
We keep "test" as it is, and we cut "trainval" into two parts:
    TRAIN (80 %)  -> used to fit the classifier
    VAL   (20 %)  -> used to pick settings (for example the best k of K-NN)

Why stratify?
-------------
Each breed has about 100 trainval images. If we took a purely random 20 %,
one breed could get 12 VAL images and another breed 28. Then VAL accuracy
would depend on "which breeds happened to land in VAL", not only on how good
the features are. So we split INSIDE every breed: every breed gives 20 % of
its own images to VAL. This keeps the breed proportions the same in TRAIN and VAL.

Saved once, reused everywhere
-----------------------------
The image ids of each split are saved ONE time in data/splits/*.npy.
Every later stage loads these files, so all stages use exactly the same split.
`make_splits` does not overwrite existing files unless force=True.
"""
import numpy as np

from src import config

# The three split names, in a fixed order.
SPLIT_NAMES = ["train", "val", "test"]


def split_file_path(split_name):
    """Path of the .npy file that stores one split, e.g. data/splits/train_indices.npy."""
    return config.SPLITS_DIR / f"{split_name}_indices.npy"


def stratified_split(labels, val_ratio, seed):
    """Split positions 0..N-1 into TRAIN and VAL, breed by breed.

    labels    : array of N integers, labels[i] = breed of sample i
    val_ratio : fraction that goes to VAL (0.2 means 20 %)
    seed      : random seed, so the split is the same every time we run it

    Returns two sorted arrays of POSITIONS into `labels`:
        train_positions, val_positions
    """
    # One random generator for the whole split. Same seed -> same shuffles.
    random_generator = np.random.default_rng(seed)

    train_positions = []
    val_positions = []

    # Go over the breeds one by one (np.unique gives them sorted: 0, 1, 2, ...).
    all_breeds = np.unique(labels)
    for breed in all_breeds:

        # Step 1: find the positions of all samples of this breed.
        positions_of_this_breed = np.flatnonzero(labels == breed)

        # Step 2: shuffle them randomly (in place).
        random_generator.shuffle(positions_of_this_breed)

        # Step 3: decide how many go to VAL, e.g. 0.2 * 100 = 20 images.
        number_for_val = int(round(val_ratio * len(positions_of_this_breed)))

        # Step 4: the first `number_for_val` shuffled positions go to VAL,
        #         all the rest go to TRAIN.
        val_part = positions_of_this_breed[:number_for_val]
        train_part = positions_of_this_breed[number_for_val:]

        val_positions.extend(val_part)
        train_positions.extend(train_part)

    # Step 5: sort the positions so the order does not depend on the shuffle.
    train_positions = np.sort(np.array(train_positions))
    val_positions = np.sort(np.array(val_positions))
    return train_positions, val_positions


def make_splits(df, force=False):
    """Create the TRAIN / VAL / TEST lists of image ids and save them to disk.

    df    : the dataset table (one row per image) with the columns
            image_id, label and official_split ("trainval" or "test").
    force : if False and the files already exist, just load them.

    Returns a dict: {"train": image_ids, "val": image_ids, "test": image_ids}
    """
    # If the split files already exist, do not make a new split: reuse the old one.
    all_files_exist = True
    for split_name in SPLIT_NAMES:
        if not split_file_path(split_name).exists():
            all_files_exist = False
    if all_files_exist and not force:
        return load_splits()

    # Read the settings (VAL_RATIO = 0.2, RANDOM_SEED = 42) from the config.
    dataset_settings = config.load("dataset")
    val_ratio = dataset_settings["VAL_RATIO"]
    seed = dataset_settings["RANDOM_SEED"]

    # Take only the official "trainval" rows; these are the ones we split.
    trainval_rows = df[df.official_split == "trainval"]
    trainval_labels = trainval_rows["label"].to_numpy()
    trainval_image_ids = trainval_rows["image_id"].to_numpy()

    # Split the trainval POSITIONS breed by breed.
    train_positions, val_positions = stratified_split(trainval_labels, val_ratio, seed)

    # Turn positions into image ids.
    train_image_ids = trainval_image_ids[train_positions]
    val_image_ids = trainval_image_ids[val_positions]

    # The official test set is used as it is (no change).
    test_rows = df[df.official_split == "test"]
    test_image_ids = test_rows["image_id"].to_numpy()

    splits = {
        "train": train_image_ids,
        "val": val_image_ids,
        "test": test_image_ids,
    }

    # Save each split to its own .npy file as 64-bit integers.
    for split_name in SPLIT_NAMES:
        image_ids = splits[split_name].astype(np.int64)
        np.save(split_file_path(split_name), image_ids)

    return splits


def load_splits():
    """Load the saved splits.

    Returns {"train": image_ids, "val": image_ids, "test": image_ids}
    (each one is a sorted int64 array).
    """
    splits = {}
    for split_name in SPLIT_NAMES:
        splits[split_name] = np.load(split_file_path(split_name))
    return splits


def check_no_overlap(splits):
    """Return True if no image id appears in more than one split.

    A test image that is also in TRAIN would be "data leakage": the model
    would be tested on an image it already saw, so the accuracy would be fake.
    """
    train_ids = set(splits["train"].tolist())
    val_ids = set(splits["val"].tolist())
    test_ids = set(splits["test"].tolist())

    train_and_val_share = len(train_ids & val_ids) > 0
    train_and_test_share = len(train_ids & test_ids) > 0
    val_and_test_share = len(val_ids & test_ids) > 0

    if train_and_val_share or train_and_test_share or val_and_test_share:
        return False
    return True
