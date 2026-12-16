"""STEP 04 - Network 2 (transformer): Swin-Tiny, ImageNet-pretrained, fine-tuned.

Two trials (the spec allows at most 8): the shared settings of step 02 with two learning rates.
The trial with the best VAL accuracy is kept and tested once on TEST.
Output: results/milestone2/classifiers/swin_t.json (+ confusion matrices).

Run:  python -m src.milestone2.step04_transformer_swin
"""
from src.milestone2.step02_training_loop import CLS_DIR, load_result, run_trials

MODEL_NAME = "swin_t"
TRIALS = [{"lr": 1e-3}, {"lr": 3e-4}]


def main(retrain=False):
    if (CLS_DIR / f"{MODEL_NAME}.json").exists() and not retrain:
        print("saved result found (use retrain=True to train again)")
        return load_result(MODEL_NAME)
    return run_trials(MODEL_NAME, TRIALS)


if __name__ == "__main__":
    main()
