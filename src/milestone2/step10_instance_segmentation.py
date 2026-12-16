"""STEP 10 - Instance segmentation: Mask R-CNN (ResNet-50 FPN, COCO-pretrained) finds each pet,
draws its box and its mask. One class (pet) plus background.

Targets built from the trimap:
  * instance mask = pet pixels + border pixels (we MERGE the border into the pet, because the
    border is the outline of the animal; without it the mask would have a hole around the edge),
  * box = smallest rectangle around that mask, label = 1 (pet).
Training uses the built-in multi-task loss of Mask R-CNN (classification + box + mask + RPN).
We try two learning rates and keep the epoch with the best VAL mask AP.
Report: box AP and mask AP at IoU 0.5 and averaged over 0.5:0.95 on VAL and TEST.

Run:  python -m src.milestone2.step10_instance_segmentation
"""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from src import config
from src.milestone2.step01_prepare_data import M2_DIR, M2_TABLES, SEED, WEIGHTS_DIR, load_cache, split_ids

torch.set_num_threads(4)

# ---------------- values we chose ----------------
LEARNING_RATES = [0.01, 0.005]   # SGD learning rates tried on VAL
MAX_EPOCHS = 3                   # epoch budget; the best epoch on VAL is kept
BATCH_SIZE = 4
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
TRAINABLE_BACKBONE_LAYERS = 0    # ResNet-50 body frozen; FPN, RPN and the heads are trained
SCORE_THRESHOLD = 0.5            # a detection counts as a pet when its score is above this
IMAGE_SIZE = 256
MAX_DETECTIONS = 10              # at most 10 detections per image (an image shows 1-2 pets)
RPN_PROPOSALS_TRAIN = 500        # region proposals kept per image when training (default 2000)
RPN_PROPOSALS_TEST = 300         # region proposals kept per image when predicting (default 1000)
ROI_SAMPLES = 128                # proposals per image used to train the box head (default 512)

INST_DIR = M2_DIR / "instance"
INST_DIR.mkdir(parents=True, exist_ok=True)
PRED_FILE = config.CACHE_DIR / "m2_instance_test_pred.npy"   # predicted TEST pet masks (for step 11)


class PetInstances(torch.utils.data.Dataset):
    """Image (3x256x256, values 0..1) and its target dict: boxes, labels, masks."""

    def __init__(self, split, train=False):
        self.ids = split_ids(split)
        self.images, self.masks = load_cache()
        self.train = train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = torch.from_numpy(np.array(self.images[self.ids[i]])).permute(2, 0, 1).float() / 255
        pet = torch.from_numpy(np.array(self.masks[self.ids[i]]) != 1)   # pet + border = not background
        if self.train and torch.rand(1).item() < 0.5:
            img, pet = img.flip(-1), pet.flip(-1)
        if not pet.any():      # 14 trimaps of the dataset are all background: no pet to find
            return img, {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64),
                         "masks": torch.zeros((0, *pet.shape), dtype=torch.uint8)}
        ys, xs = torch.where(pet)
        box = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)
        target = {"boxes": box, "labels": torch.tensor([1]), "masks": pet[None].to(torch.uint8)}
        return img, target


def collate(batch):
    return tuple(zip(*batch))


def build_model():
    model = maskrcnn_resnet50_fpn(weights="DEFAULT", trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
                                  min_size=IMAGE_SIZE, max_size=IMAGE_SIZE,
                                  box_detections_per_img=MAX_DETECTIONS,
                                  rpn_pre_nms_top_n_train=2 * RPN_PROPOSALS_TRAIN,
                                  rpn_post_nms_top_n_train=RPN_PROPOSALS_TRAIN,
                                  rpn_pre_nms_top_n_test=2 * RPN_PROPOSALS_TEST,
                                  rpn_post_nms_top_n_test=RPN_PROPOSALS_TEST,
                                  box_batch_size_per_image=ROI_SAMPLES)
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)          # background + pet
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


def evaluate(model, split, keep_masks=False):
    """Box AP and mask AP (IoU 0.5 and 0.5:0.95) with the torchmetrics COCO evaluator."""
    loader = torch.utils.data.DataLoader(PetInstances(split), batch_size=8, collate_fn=collate)
    metric = MeanAveragePrecision(iou_type=("bbox", "segm"))
    model.eval()
    pet_masks = []
    start = time.perf_counter()
    with torch.no_grad():
        for images, targets in loader:
            outputs = model(list(images))
            preds = [{"boxes": o["boxes"], "scores": o["scores"], "labels": o["labels"],
                      "masks": (o["masks"][:, 0] > 0.5).to(torch.uint8)} for o in outputs]
            metric.update(preds, [{k: t[k] for k in ["boxes", "labels", "masks"]} for t in targets])
            if keep_masks:   # one pet mask per image: union of the confident detections
                for o in outputs:
                    keep = o["scores"] > SCORE_THRESHOLD
                    m = (o["masks"][keep, 0] > 0.5).any(0) if keep.any() else torch.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=torch.bool)
                    pet_masks.append(m.numpy())
    ms = 1000 * (time.perf_counter() - start) / len(loader.dataset)
    r = metric.compute()
    result = {"box_ap50": float(r["bbox_map_50"]), "box_ap": float(r["bbox_map"]),
              "mask_ap50": float(r["segm_map_50"]), "mask_ap": float(r["segm_map"]),
              "inference_ms_per_image": ms}
    return (result, np.stack(pet_masks)) if keep_masks else result


def train(lr):
    torch.manual_seed(SEED)
    model = build_model()
    loader = torch.utils.data.DataLoader(PetInstances("train", train=True), batch_size=BATCH_SIZE,
                                         shuffle=True, collate_fn=collate)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    history = {"lr": lr, "train_loss": [], "val_mask_ap": [], "val_box_ap": []}
    best_ap, best_state = -1.0, None
    start = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.0
        for step, (images, targets) in enumerate(loader):
            losses = model(list(images), list(targets))     # dict of the 5 built-in losses
            loss = sum(losses.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            if step % 100 == 0:
                print(f"    batch {step}/{len(loader)}  loss {loss.item():.3f}  {time.perf_counter() - start:.0f} s")
        val = evaluate(model, "val")
        history["train_loss"].append(total / len(loader.dataset))
        history["val_mask_ap"].append(val["mask_ap"])
        history["val_box_ap"].append(val["box_ap"])
        print(f"  lr {lr} epoch {epoch + 1}: loss {history['train_loss'][-1]:.3f}  VAL mask AP {val['mask_ap']:.3f}")
        if val["mask_ap"] > best_ap:
            best_ap, best_state, history["best_epoch"] = val["mask_ap"], copy.deepcopy(model.state_dict()), epoch + 1
    history["best_val_mask_ap"] = best_ap
    history["train_seconds"] = time.perf_counter() - start
    model.load_state_dict(best_state)
    return model, history


def main(retrain=False):
    out = INST_DIR / "instance_results.json"
    if out.exists() and not retrain:
        print("saved result found (use retrain=True to train again)")
        return json.load(open(out))
    trials, best = [], None
    for lr in LEARNING_RATES:
        model, hist = train(lr)
        trials.append(hist)
        if best is None or hist["best_val_mask_ap"] > best[1]["best_val_mask_ap"]:
            best = (model, hist)
    model, hist = best
    torch.save(model.state_dict(), WEIGHTS_DIR / "maskrcnn_instance.pt")
    val = evaluate(model, "val")
    test, test_masks = evaluate(model, "test", keep_masks=True)
    np.save(PRED_FILE, test_masks)
    result = {"model": "Mask R-CNN ResNet-50 FPN", "trials": trials, "chosen_lr": hist["lr"],
              "chosen_epoch": hist["best_epoch"], "params": sum(p.numel() for p in model.parameters()),
              "train_seconds": sum(t["train_seconds"] for t in trials), "val": val, "test": test}
    json.dump(result, open(out, "w"), indent=2)
    rows = [{"setting": f"lr={t['lr']}, best epoch {t['best_epoch']}", "split": "VAL",
             "mask_ap": t["best_val_mask_ap"], "train_s": t["train_seconds"]} for t in trials]
    for split, r in [("VAL (chosen)", val), ("TEST (chosen)", test)]:
        rows.append({"setting": f"lr={hist['lr']}, epoch {hist['best_epoch']}", "split": split, **r,
                     "train_s": result["train_seconds"]})
    pd.DataFrame(rows).to_csv(M2_TABLES / "table_2_3_instance_segmentation.csv", index=False)
    print("TEST:", test)
    return result


if __name__ == "__main__":
    main()
