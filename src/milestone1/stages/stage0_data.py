"""STAGE 0 - dataset index, validation, stratified splits, label/id arrays, image caches.

Matrix view: no feature matrix yet. We create the ROW IDENTITY that every later
matrix follows: TRAIN / VAL / TEST lists of image_ids (sorted) and the label
vector of each split, y_split[i] = breed of image ids_split[i].
"""
import numpy as np
import pandas as pd

from src import config
from src.milestone1.data import dataset
from src.milestone1.data import splitting
from src.milestone1.reporting.experiment_log import log, hardware


def run(force_splits=False):
    df = dataset.build_index()
    df, report = dataset.validate(df)
    assert report["n_images"] == 7349 and report["n_breeds"] == 37 and not report["unreadable"], report
    splits = splitting.make_splits(df, force=force_splits)
    assert splitting.check_no_overlap(splits)

    df["split"] = "test"
    df.loc[df.image_id.isin(splits["train"]), "split"] = "train"
    df.loc[df.image_id.isin(splits["val"]), "split"] = "val"
    df.drop(columns=["path"]).to_csv(config.DATA_DIR / "dataset_index.csv", index=False)

    names = dataset.breed_names(df)
    config.save_json({"label_to_breed": names}, config.DATA_DIR / "breeds.json")
    for s, ids in splits.items():
        y = df.set_index("image_id").loc[ids, "label"].to_numpy()
        (config.FEATURES_DIR / "labels").mkdir(parents=True, exist_ok=True)
        (config.FEATURES_DIR / "image_ids").mkdir(parents=True, exist_ok=True)
        np.save(config.FEATURES_DIR / "labels" / f"{s}_labels.npy", y.astype(np.int64))
        np.save(config.FEATURES_DIR / "image_ids" / f"{s}_image_ids.npy", ids.astype(np.int64))

    dist = df.pivot_table(index="breed", columns="split", values="image_id", aggfunc="count").fillna(0).astype(int)
    dist = dist[["train", "val", "test"]]
    dist.insert(0, "label", [names.index(b) for b in dist.index])
    dist.insert(1, "species", df.drop_duplicates("breed").set_index("breed").loc[dist.index, "species"])
    dist = dist.sort_values("label")
    dist["total"] = dist[["train", "val", "test"]].sum(axis=1)
    dist.to_csv(config.TABLES_DIR / "dataset_breed_distribution.csv")
    counts = {s: int(len(v)) for s, v in splits.items()}
    summary = {"counts": counts, "validation": {k: v for k, v in report.items() if k != "unreadable"},
               "unreadable": report["unreadable"], "seed": config.load("dataset")["RANDOM_SEED"],
               "val_ratio": config.load("dataset")["VAL_RATIO"],
               "val_share_per_breed": {"min": float((dist.val / (dist.train + dist.val)).min()),
                                       "max": float((dist.val / (dist.train + dist.val)).max())},
               "hardware": hardware()}
    config.save_json(summary, config.METRICS_DIR / "stage0_dataset.json")
    log("stage0", "dataset indexed and split", **counts)

    for size in (128, 96, 64, 224):
        dataset.resized_cache(df, size)
    log("stage0", "resized image caches built", sizes=[128, 96, 64, 224])
    return df, splits


if __name__ == "__main__":
    run()
