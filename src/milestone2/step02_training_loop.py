"""STEP 02 - Our own training and evaluation loop for the classifiers.

Used by steps 03, 04, 05 (the three networks) and 07, 08 (hyper-parameter search).
It does four things:
  1. build_classifier : loads an ImageNet-pretrained network, freezes the early blocks,
                        and puts a new 37-breed head on top.
  2. train_classifier : trains with AdamW + cross-entropy, checks VAL after every epoch,
                        stops early when VAL accuracy stops improving, keeps the best weights.
  3. predict          : runs the network on a split and returns the predicted labels.
  4. run_trials       : tries a few settings, keeps the best on VAL, tests it ONCE on TEST.
"""
import copy
import json
import time

import numpy as np
import torch
import torchvision.models as tvm

from src.milestone1.classification.evaluation import accuracy, confusion_matrix, macro_f1
from src.milestone2.step01_prepare_data import (M2_DIR, N_CLASSES, SEED, WEIGHTS_DIR,
                                                PetClassification)

torch.set_num_threads(4)

# ---------------- shared training rules (identical for all three networks) ----------------
BASE_SETTINGS = {
    "lr": 1e-3,                 # learning rate of AdamW
    "weight_decay": 0.05,       # AdamW weight decay
    "batch_size": 32,           # images per step
    "dropout": 0.2,             # dropout before the new head
    "label_smoothing": 0.1,     # soft targets in the cross-entropy loss
    "min_crop_scale": 0.6,      # augmentation strength: random crop keeps 60-100 % of the image
    "trainable_blocks": 2,      # how many of the last blocks of model.features are fine-tuned
    "max_epochs": 6,            # epoch budget
    "patience": 2,              # early stopping: stop after 2 epochs without a better VAL accuracy
}

CLS_DIR = M2_DIR / "classifiers"
CLS_DIR.mkdir(parents=True, exist_ok=True)


def build_classifier(name, trainable_blocks, dropout):
    """Pretrained network + new head. Only the last `trainable_blocks` blocks and the head train."""
    if name == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights="DEFAULT")
        model.classifier = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(1280, N_CLASSES))
    elif name == "swin_t":
        model = tvm.swin_t(weights="DEFAULT")
        model.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(768, N_CLASSES))
    elif name == "convnext_tiny":
        model = tvm.convnext_tiny(weights="DEFAULT")
        model.classifier[2] = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(768, N_CLASSES))
    else:
        raise ValueError(name)
    n_frozen = len(model.features) - trainable_blocks
    for p in model.features[:n_frozen].parameters():
        p.requires_grad = False
    model.n_frozen = n_frozen
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    return total, trainable, size_mb


def predict(model, split, batch_size=64):
    """Labels predicted for every image of a split, plus milliseconds per image."""
    data = PetClassification(split, train=False)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False)
    model.eval()
    preds = []
    start = time.perf_counter()
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x).argmax(1).numpy())
    ms_per_image = 1000 * (time.perf_counter() - start) / len(data)
    return data.labels, np.concatenate(preds), ms_per_image


def train_classifier(name, settings, verbose=True):
    """Train one network with one setting. Returns the best model (on VAL) and its history."""
    s = {**BASE_SETTINGS, **settings}
    torch.manual_seed(SEED)
    model = build_classifier(name, s["trainable_blocks"], s["dropout"])
    train_data = PetClassification("train", train=True, min_crop_scale=s["min_crop_scale"])
    loader = torch.utils.data.DataLoader(train_data, batch_size=s["batch_size"], shuffle=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=s["lr"], weight_decay=s["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=s["max_epochs"])
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=s["label_smoothing"])

    history = {"train_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_acc, best_state, bad_epochs = -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(s["max_epochs"]):
        model.train()
        model.features[:model.n_frozen].eval()      # frozen blocks keep their BatchNorm statistics
        total_loss, correct, seen = 0.0, 0, 0
        for x, y in loader:
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        scheduler.step()
        y_val, p_val, _ = predict(model, "val")
        val_acc = accuracy(y_val, p_val)
        history["train_loss"].append(total_loss / seen)
        history["train_acc"].append(correct / seen)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(macro_f1(y_val, p_val, N_CLASSES))
        if verbose:
            print(f"  epoch {epoch + 1}: loss {total_loss / seen:.3f}  train acc {correct / seen:.3f}  VAL acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc, best_state, bad_epochs = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= s["patience"]:
                print("  early stop")
                break
    model.load_state_dict(best_state)
    history["train_seconds"] = time.perf_counter() - start
    history["best_val_acc"] = best_acc
    history["settings"] = s
    return model, history


def run_trials(name, trials):
    """Train each setting in `trials`, keep the best on VAL, then evaluate it ONCE on TEST."""
    results, best = [], None
    for i, trial in enumerate(trials):
        print(f"{name} trial {i + 1}/{len(trials)}: {trial}")
        model, hist = train_classifier(name, trial)
        results.append(hist)
        if best is None or hist["best_val_acc"] > best[1]["best_val_acc"]:
            best = (model, hist)
    model, hist = best
    torch.save(model.state_dict(), WEIGHTS_DIR / f"{name}.pt")

    y_val, p_val, _ = predict(model, "val")
    y_test, p_test, test_ms = predict(model, "test")
    total, trainable, size_mb = count_parameters(model)
    summary = {
        "model": name, "trials": results, "chosen_settings": hist["settings"],
        "val_acc": accuracy(y_val, p_val), "val_f1": macro_f1(y_val, p_val, N_CLASSES),
        "test_acc": accuracy(y_test, p_test), "test_f1": macro_f1(y_test, p_test, N_CLASSES),
        "params_total": total, "params_trainable": trainable, "size_mb": size_mb,
        "train_seconds": sum(r["train_seconds"] for r in results),
        "chosen_train_seconds": hist["train_seconds"], "inference_ms_per_image": test_ms,
    }
    np.save(CLS_DIR / f"cm_{name}_test.npy", confusion_matrix(y_test, p_test, N_CLASSES))
    np.save(CLS_DIR / f"cm_{name}_val.npy", confusion_matrix(y_val, p_val, N_CLASSES))
    with open(CLS_DIR / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{name}: VAL acc {summary['val_acc']:.3f}  TEST acc {summary['test_acc']:.3f}")
    return summary


def load_result(name):
    with open(CLS_DIR / f"{name}.json") as f:
        return json.load(f)
