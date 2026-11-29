"""STAGE 3 - Method 2: frozen ImageNet-pretrained Swin-Tiny as a feature extractor.

Why Swin-Tiny (28 M parameters, 4.5 GFLOPs at 224)? Among the three suggested models it
has the best ImageNet-1k accuracy for its cost (81.2 % top-1 vs 79.9 % DeiT-S and ~77.9 %
ViT-B/16 trained on ImageNet-1k only) and it is 3x smaller and faster than ViT-B/16
(86 M, 17.6 GFLOPs), which matters on a laptop CPU without a GPU. Its hierarchical
windows also give multi-scale features (fur texture + body shape).

Pipeline per image:
  224x224 RGB uint8 -> /255 -> (x - mean_ImageNet) / std_ImageNet -> Swin-T with the
  classification head removed (num_classes=0) -> final LayerNorm -> global average pool
  over the 7x7 tokens -> one 768-D vector.
The network is in eval() mode, requires_grad=False and runs under torch.no_grad():
no training, no fine-tuning, no gradient is ever computed.
"""
import time
import urllib.request

import numpy as np

from src import config


def weights_path():
    cfg = config.load("transformer")
    p = config.DATA_DIR / "weights" / cfg["WEIGHTS_URL"].rsplit("/", 1)[1]
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", cfg["WEIGHTS_URL"])
        urllib.request.urlretrieve(cfg["WEIGHTS_URL"], p)
    return p


def build_model():
    import torch
    import timm
    from timm.models.swin_transformer import checkpoint_filter_fn
    cfg = config.load("transformer")
    model = timm.create_model(cfg["TRANSFORMER_BACKBONE"], pretrained=False, num_classes=1000)
    sd = torch.load(weights_path(), map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    model.load_state_dict(checkpoint_filter_fn(sd, model), strict=True)
    model.reset_classifier(0)              # remove the 1000-class head -> pooled 768-D output
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)            # frozen
    return model


def normalise_batch(imgs_uint8):
    """(B, 224, 224, 3) uint8 -> (B, 3, 224, 224) float tensor with ImageNet normalisation."""
    import torch
    cfg = config.load("transformer")
    x = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).float().div_(255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(cfg["IMAGENET_MEAN"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["IMAGENET_STD"]).view(1, 3, 1, 1)
    return (x - mean) / std


def extract(images_224, rows, model=None):
    """Embeddings for images_224[rows] -> (len(rows), 768) float32, seconds per image."""
    import torch
    cfg = config.load("transformer")
    model = model or build_model()
    out = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(rows), cfg["BATCH_SIZE"]):
            batch = images_224[rows[s:s + cfg["BATCH_SIZE"]]]
            out.append(model(normalise_batch(batch)).numpy())
    dt = time.perf_counter() - t0
    return np.vstack(out).astype(np.float32), dt / len(rows)


def describe_model(model=None):
    """Parameter count and stage-by-stage shapes for the architecture diagram."""
    import torch
    model = model or build_model()
    n_params = sum(p.numel() for p in model.parameters())
    shapes = []
    x = normalise_batch(np.zeros((1, 224, 224, 3), np.uint8))
    with torch.no_grad():
        h = model.patch_embed(x); shapes.append(("patch_embed (4x4 patches, linear 48->96)", tuple(h.shape)))
        for i, layer in enumerate(model.layers):
            h = layer(h); shapes.append((f"stage {i+1} ({len(layer.blocks)} Swin blocks)", tuple(h.shape)))
        h = model.norm(h); shapes.append(("final LayerNorm", tuple(h.shape)))
        h = model.forward_head(h); shapes.append(("global average pool (head removed)", tuple(h.shape)))
    return {"n_parameters": int(n_params), "shapes": shapes,
            "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
