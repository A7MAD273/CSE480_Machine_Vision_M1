"""Pack everything the browser test page needs besides the networks (see export_web_models.py):

  runtime/runtime.*.js  ONNX Runtime Web (the library that runs the networks), as base64 text
  js/gallery.js         one TEST image per breed with its true label and true mask

The gallery images are the original JPEG files of the dataset and are drawn at random (seed 42)
from TEST, so the networks never saw them in training and nobody picked the easy ones.

Run:  python -m tools.milestone2.build_pet_tester_assets --ort-dist <folder of onnxruntime-web/dist>
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src import config
from src.milestone2.step01_prepare_data import CACHE_SIZE, SEED, load_index, split_ids
from tools.milestone2.export_web_models import PART_CHARS

PAGE_DIR = config.ROOT / "dashboard" / "pet_tester"
RUNTIME_FILES = {                  # one version for the processor and one for the graphics card (WebGPU)
    "cpu_js": "ort.wasm.min.js", "cpu_mjs": "ort-wasm-simd-threaded.mjs", "cpu_wasm": "ort-wasm-simd-threaded.wasm",
    "gpu_js": "ort.webgpu.min.js", "gpu_mjs": "ort-wasm-simd-threaded.asyncify.mjs",
    "gpu_wasm": "ort-wasm-simd-threaded.asyncify.wasm"}


def data_url(data, kind):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def pack_runtime(dist):
    for name, file in RUNTIME_FILES.items():
        text = base64.b64encode((dist / file).read_bytes()).decode()
        for i in range(0, len(text), PART_CHARS):
            part = i // PART_CHARS
            (PAGE_DIR / "runtime" / f"{name}.{part}.js").write_text(f'petPart("{name}",{part},"{text[i:i + PART_CHARS]}");\n')


def build_gallery():
    df, root = load_index(), config.dataset_path()
    test = df.loc[split_ids("test")]
    rng = np.random.default_rng(SEED)
    items = []
    for label in sorted(test["label"].unique()):
        row = test[test["label"] == label].iloc[rng.integers((test["label"] == label).sum())]
        name = row["image_name"]
        mask = Image.open(root / "annotations" / "trimaps" / f"{name}.png").resize((CACHE_SIZE, CACHE_SIZE), Image.NEAREST)
        png = io.BytesIO()
        Image.fromarray(np.asarray(mask) - 1).save(png, "PNG")      # pixel value = class 0, 1, 2
        items.append({"name": name, "label": int(label), "species": row["species"],
                      "image": data_url((root / "images" / f"{name}.jpg").read_bytes(), "jpeg"),
                      "mask": data_url(png.getvalue(), "png")})
    species = df.drop_duplicates("label").sort_values("label")
    breeds = [{"name": b.replace("_", " ").title(), "species": s} for b, s in zip(species["breed"], species["species"])]
    (PAGE_DIR / "js" / "gallery.js").write_text(
        "window.PET_BREEDS = " + json.dumps(breeds) + ";\nwindow.PET_GALLERY = " + json.dumps(items, indent=0) + ";\n")
    print(len(items), "gallery images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ort-dist", type=Path)
    args = parser.parse_args()
    if args.ort_dist:
        pack_runtime(args.ort_dist)
    build_gallery()
