"""STEP 05 - Network 3 (our choice): ConvNeXt-Tiny, ImageNet-pretrained, fine-tuned.

Two trials (the spec allows at most 8): the shared settings of step 02 with two learning rates.
The trial with the best VAL accuracy is kept and tested once on TEST.
Output: results/milestone2/classifiers/convnext_tiny.json (+ confusion matrices).

Run:  python -m src.milestone2.step05_convnext
"""
from src.milestone2.step02_training_loop import CLS_DIR, load_result, run_trials

MODEL_NAME = "convnext_tiny"
TRIALS = [{"lr": 1e-3}, {"lr": 3e-4}]


def main(retrain=False):
    if (CLS_DIR / f"{MODEL_NAME}.json").exists() and not retrain:
        print("saved result found (use retrain=True to train again)")
        return load_result(MODEL_NAME)
    return run_trials(MODEL_NAME, TRIALS)


if __name__ == "__main__":
    main()
