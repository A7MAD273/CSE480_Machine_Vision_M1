"""Export the trained Milestone 2 networks for the browser test page (dashboard/pet_tester/).

Every network becomes one ONNX file whose input is the 256 x 256 RGB image of step 01 (uint8).
Cropping, scaling and normalisation are done inside the ONNX graph, exactly as in training.
To keep the files small the weights are stored as 8-bit integers (one scale per output channel)
and turned back into 32-bit floats when the page loads them; all calculations stay in float32.

A page opened with a double click cannot read binary files next to it, so each ONNX file is
written as base64 text inside small .js files that the page loads with <script>.

Run:  python -m tools.milestone2.export_web_models          (needs: pip install onnx onnxslim)
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import onnx
import onnxslim
import torch
from onnx import helper, numpy_helper

from src import config
from src.milestone2 import step09_semantic_segmentation as semantic
from src.milestone2 import step10_instance_segmentation as instance
from src.milestone2.step01_prepare_data import CACHE_SIZE, CROP_SIZE, IMAGENET_MEAN, IMAGENET_STD, WEIGHTS_DIR
from src.milestone2.step02_training_loop import build_classifier

OUT_DIR = config.ROOT / "dashboard" / "pet_tester" / "models"
OPSET = 17
MIN_VALUES = 2048                  # smaller weight arrays stay float32
PART_CHARS = 24_000_000            # characters of base64 per .js file (each stays well under GitHub's limit)

CLASSIFIERS = {"efficientnet_b0": "efficientnet_b0.pt", "swin_t": "swin_t.pt", "convnext_tiny": "convnext_tiny_tuned.pt"}


class Classifier(torch.nn.Module):
    """uint8 image (256, 256, 3) -> 37 probabilities."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        a = (CACHE_SIZE - CROP_SIZE) // 2
        x = image[a:a + CROP_SIZE, a:a + CROP_SIZE].permute(2, 0, 1)[None].float() / 255
        return self.net((x - self.mean) / self.std).softmax(1)[0]


class Semantic(torch.nn.Module):
    """uint8 image (256, 256, 3) -> class of every pixel (0 pet, 1 background, 2 border)."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image):
        x = image.permute(2, 0, 1)[None].float() / 255
        return self.net((x - self.mean) / self.std)["out"][0].argmax(0).to(torch.uint8)


class Instance(torch.nn.Module):
    """uint8 image (256, 256, 3) -> boxes (n, 4), scores (n), masks (n, 256, 256) with values 0..1."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        out = self.net([image.permute(2, 0, 1).float() / 255])
        out = out[1][0] if isinstance(out, tuple) else out[0]
        return out["boxes"], out["scores"], out["masks"][:, 0]


def load_model(name, weights_dir):
    """The network of the step files with our trained weights, in evaluation mode."""
    if name in CLASSIFIERS:
        net, file, wrap = build_classifier(name, 2, 0.0), CLASSIFIERS[name], Classifier
    elif name == "deeplabv3":
        net, file, wrap = semantic.build_model(), "deeplabv3_semantic.pt", Semantic
    else:
        net, file, wrap = instance.build_model(), "maskrcnn_instance.pt", Instance
    net.load_state_dict(torch.load(weights_dir / file, map_location="cpu"))
    return wrap(net).eval()


def store_weights_as_int8(model):
    """Replace every large float32 weight by int8 values + DequantizeLinear (one scale per channel)."""
    graph, new_nodes = model.graph, []
    for init in list(graph.initializer):
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.ndim < 2 or w.size < MIN_VALUES:
            continue
        axis = 0 if w.ndim == 4 else w.ndim - 1        # output channel of a convolution / a MatMul
        other = tuple(i for i in range(w.ndim) if i != axis)
        scale = np.maximum(np.abs(w).max(axis=other), 1e-12).astype(np.float32) / 127
        shape = [-1 if i == axis else 1 for i in range(w.ndim)]
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        name = init.name
        graph.initializer.remove(init)
        graph.initializer.append(numpy_helper.from_array(q, name + "_int8"))
        graph.initializer.append(numpy_helper.from_array(scale, name + "_scale"))
        graph.initializer.append(numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_zero"))
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_int8", name + "_scale", name + "_zero"],
                                          [name], axis=axis))
    for node in reversed(new_nodes):
        graph.node.insert(0, node)
    return model


def write_js(name, data):
    """Save the bytes as base64 inside <name>.0.js, <name>.1.js, ... Returns the number of files."""
    for old in OUT_DIR.glob(f"{name}.*.js"):
        old.unlink()
    text = base64.b64encode(data).decode()
    parts = [text[i:i + PART_CHARS] for i in range(0, len(text), PART_CHARS)]
    for i, part in enumerate(parts):
        (OUT_DIR / f"{name}.{i}.js").write_text(f'petPart("{name}",{i},"{part}");\n')
    return len(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--onnx-dir", type=Path, default=config.CACHE_DIR / "web_onnx")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    image = torch.randint(0, 255, (CACHE_SIZE, CACHE_SIZE, 3), dtype=torch.uint8)
    manifest = {}
    for name in [*CLASSIFIERS, "deeplabv3", "maskrcnn"]:
        outputs = {"deeplabv3": ["classes"], "maskrcnn": ["boxes", "scores", "masks"]}.get(name, ["probabilities"])
        path = args.onnx_dir / f"{name}.onnx"
        torch.onnx.export(load_model(name, args.weights), (image,), str(path), opset_version=OPSET,
                          input_names=["image"], output_names=outputs, dynamo=False)
        model = store_weights_as_int8(onnxslim.slim(str(path)))      # slim: remove constant calculations
        onnx.checker.check_model(model)
        small = args.onnx_dir / f"{name}.int8.onnx"
        onnx.save(model, str(small))
        data = small.read_bytes()
        manifest[name] = {"parts": write_js(name, data), "bytes": len(data)}
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB -> {len(data) / 1e6:.1f} MB, {manifest[name]['parts']} file(s)")
    (OUT_DIR / "manifest.js").write_text("window.PET_MODELS = " + json.dumps(manifest) + ";\n")


if __name__ == "__main__":
    main()
