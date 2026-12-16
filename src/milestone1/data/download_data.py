"""Download Oxford-IIIT Pet into data/raw/oxford-iiit-pet (about 800 MB).

    python -m src.milestone1.data.download_data

Source: the fast.ai S3 mirror of the official archive (same images/ and annotations/).
If it fails, download images.tar.gz and annotations.tar.gz from
https://www.robots.ox.ac.uk/~vgg/data/pets/ and extract both into data/raw/oxford-iiit-pet/.
"""
import tarfile
import urllib.request

from src import config


def main():
    cfg = config.load("dataset")
    raw = config.DATA_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if (raw / "oxford-iiit-pet" / "annotations" / "trainval.txt").exists():
        print("dataset already present"); return
    tgz = raw / "oxford-iiit-pet.tgz"
    if not tgz.exists():
        print("downloading", cfg["DATASET_URL_PRIMARY"])
        urllib.request.urlretrieve(cfg["DATASET_URL_PRIMARY"], tgz)
    with tarfile.open(tgz) as t:
        t.extractall(raw, filter="data")
    print("extracted to", raw / "oxford-iiit-pet")


if __name__ == "__main__":
    main()
