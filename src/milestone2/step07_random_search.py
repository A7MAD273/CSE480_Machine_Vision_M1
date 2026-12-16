"""STEP 07 - Random search of hyper-parameters for the best classifier (on VAL only).

  * The best of the three networks is the one with the highest VAL accuracy in Table 2.1.
  * We tune SEVEN hyper-parameters; each trial draws one value of each at random.
  * N_TRIALS = 10 (the spec allows at most 30). To fit 10 trials in our CPU budget, each search
    trial trains for SEARCH_EPOCHS = 3 epochs; step 08 retrains the winner with the full budget.
  * Every trial is appended to a CSV as soon as it ends, so the search can be stopped and resumed.

Run:  python -m src.milestone2.step07_random_search
"""
import random

import pandas as pd

from src.milestone2.step01_prepare_data import M2_DIR, SEED
from src.milestone2.step02_training_loop import train_classifier
from src.milestone2.step06_compare_classifiers import MODELS
from src.milestone2.step02_training_loop import load_result

N_TRIALS = 10
SEARCH_EPOCHS = 3
SEARCH_SPACE = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 0.01, 0.05, 0.1],
    "batch_size": [16, 32, 64],
    "dropout": [0.0, 0.2, 0.4],
    "label_smoothing": [0.0, 0.1, 0.2],
    "min_crop_scale": [0.3, 0.6, 0.9],
    "trainable_blocks": [1, 2, 3],
}
TRIALS_FILE = M2_DIR / "random_search_trials.csv"


def best_model_name():
    return max(MODELS, key=lambda name: load_result(name)["val_acc"])


def sample_trials():
    """The same 10 random settings every time (fixed seed), never the same setting twice."""
    rng = random.Random(SEED)
    trials = []
    while len(trials) < N_TRIALS:
        trial = {hp: rng.choice(values) for hp, values in SEARCH_SPACE.items()}
        if trial not in trials:
            trials.append(trial)
    return trials


def main():
    name = best_model_name()
    print("best network on VAL:", name)
    done = pd.read_csv(TRIALS_FILE) if TRIALS_FILE.exists() else pd.DataFrame()
    for i, trial in enumerate(sample_trials()):
        if i < len(done):
            continue                                    # already finished earlier
        print(f"trial {i + 1}/{N_TRIALS}: {trial}")
        _, hist = train_classifier(name, {**trial, "max_epochs": SEARCH_EPOCHS})
        row = {"trial": i + 1, "model": name, **trial, "epochs_run": len(hist["val_acc"]),
               "val_acc": hist["best_val_acc"], "val_f1": max(hist["val_f1"]),
               "train_minutes": hist["train_seconds"] / 60}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(TRIALS_FILE, index=False)
    print(done[["trial", *SEARCH_SPACE, "val_acc"]].to_string(index=False))
    return done


if __name__ == "__main__":
    main()
