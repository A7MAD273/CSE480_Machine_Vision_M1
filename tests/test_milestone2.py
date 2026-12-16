"""Small checks of the Milestone 2 helpers (no training, no dataset needed)."""
import numpy as np
import torch

from src.milestone2.step09_semantic_segmentation import confusion, scores
from src.milestone2.step11_compare_segmentation import iou


def test_pixel_confusion_and_scores():
    gt = np.array([[0, 0, 1, 2]])
    pred = np.array([[0, 1, 1, 2]])
    cm = confusion(gt, pred)
    assert cm.sum() == 4 and cm[0, 0] == 1 and cm[0, 1] == 1
    s = scores(cm)
    assert np.isclose(s["pixel_acc"], 0.75)
    assert np.isclose(s["iou_pet"], 0.5) and np.isclose(s["iou_border"], 1.0)
    assert np.isclose(s["iou_background"], 0.5)


def test_iou_of_masks():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert np.isclose(iou(a, b), 4 / 12)
    assert iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def test_classifier_freezing():
    import torchvision.models as tvm
    from src.milestone2 import step02_training_loop as s02
    original = tvm.efficientnet_b0
    tvm.efficientnet_b0 = lambda weights=None: original(weights=None)   # no download in the test
    try:
        model = s02.build_classifier("efficientnet_b0", trainable_blocks=2, dropout=0.2)
    finally:
        tvm.efficientnet_b0 = original
    assert model.n_frozen == len(model.features) - 2
    assert not any(p.requires_grad for p in model.features[0].parameters())
    assert all(p.requires_grad for p in model.features[-1].parameters())
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 37)
