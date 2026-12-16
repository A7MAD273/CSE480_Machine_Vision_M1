"""STEP 08 - Table 2.4: retrain the best search setting with the full budget and test it ONCE.

  * Picks the trial with the highest VAL accuracy from step 07.
  * Retrains it with the full epoch budget of step 02 (6 epochs, early stopping on VAL).
  * Evaluates on TEST once and writes Table 2.4 (every trial + the chosen setting + TEST).
  * Figures: VAL accuracy against each tuned hyper-parameter, and predictions next to the truth.

Run:  python -m src.milestone2.step08_final_tuned_model
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config
from src.milestone1.classification.evaluation import accuracy, confusion_matrix, macro_f1
from src.milestone2.step01_prepare_data import (IMAGES_FILE, M2_DIR, M2_TABLES, N_CLASSES, WEIGHTS_DIR,
                                                load_index, split_ids)
from src.milestone2.step02_training_loop import BASE_SETTINGS, predict, train_classifier
from src.milestone2.step06_compare_classifiers import FIG_DIR
from src.milestone2.step07_random_search import SEARCH_SPACE, TRIALS_FILE

FINAL_FILE = M2_DIR / "tuned_final.json"


def train_final():
    trials = pd.read_csv(TRIALS_FILE)
    best = trials.loc[trials["val_acc"].idxmax()]
    name = best["model"]
    setting = {hp: best[hp].item() for hp in SEARCH_SPACE}
    setting = {hp: int(v) if hp in ("batch_size", "trainable_blocks") else float(v) for hp, v in setting.items()}
    print("chosen setting (trial", int(best["trial"]), "):", setting)
    model, hist = train_classifier(name, {**setting, "max_epochs": BASE_SETTINGS["max_epochs"]})
    torch.save(model.state_dict(), WEIGHTS_DIR / f"{name}_tuned.pt")
    y_val, p_val, _ = predict(model, "val")
    y_test, p_test, ms = predict(model, "test")                    # the ONE look at TEST
    np.save(M2_DIR / "tuned_test_predictions.npy", p_test)
    np.save(M2_DIR / "cm_tuned_test.npy", confusion_matrix(y_test, p_test, N_CLASSES))
    final = {"model": name, "chosen_trial": int(best["trial"]), "setting": setting, "history": hist,
             "val_acc": accuracy(y_val, p_val), "val_f1": macro_f1(y_val, p_val, N_CLASSES),
             "test_acc": accuracy(y_test, p_test), "test_f1": macro_f1(y_test, p_test, N_CLASSES),
             "train_minutes": hist["train_seconds"] / 60, "inference_ms_per_image": ms}
    json.dump(final, open(FINAL_FILE, "w"), indent=2)
    return final


def write_table(final):
    trials = pd.read_csv(TRIALS_FILE)
    trials["chosen"] = trials["trial"] == final["chosen_trial"]
    trials["test_acc"] = np.nan
    trials["test_f1"] = np.nan
    chosen = {"trial": "final", "model": final["model"], **final["setting"],
              "epochs_run": len(final["history"]["val_acc"]), "val_acc": final["val_acc"],
              "val_f1": final["val_f1"], "train_minutes": final["train_minutes"], "chosen": True,
              "test_acc": final["test_acc"], "test_f1": final["test_f1"]}
    table = pd.concat([trials, pd.DataFrame([chosen])], ignore_index=True)
    table.to_csv(M2_TABLES / "table_2_4_hyperparameter_search.csv", index=False)
    return table


def plot_hyperparameters():
    trials = pd.read_csv(TRIALS_FILE)
    failed = trials[trials["val_acc"] < 0.5]        # a trial that diverged would squash the y axis
    trials = trials[trials["val_acc"] >= 0.5]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, hp in zip(axes.ravel(), SEARCH_SPACE):
        ax.scatter(trials[hp], trials["val_acc"], s=40)
        if hp in ("lr", "weight_decay") and (trials[hp] > 0).all():
            ax.set_xscale("log")
        ax.set_xlabel(hp); ax.set_ylabel("VAL accuracy"); ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    for _, t in failed.iterrows():
        axes.ravel()[-1].text(0, 0.5, f"not shown: trial {t['trial']} diverged\n(lr={t['lr']}, VAL acc {t['val_acc']:.3f})")
    fig.suptitle("Random search: VAL accuracy against each hyper-parameter")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_val_accuracy_vs_hyperparameters.png", dpi=110)
    plt.close(fig)


def plot_final_curve(final):
    """Training and validation curve of the tuned network (full budget)."""
    h = final["history"]
    epochs = range(1, len(h["val_acc"]) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, h["train_acc"], "--", label="TRAIN accuracy")
    ax.plot(epochs, h["val_acc"], "-o", label="VAL accuracy")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(f"Tuned {final['model']} (trial {final['chosen_trial']} setting)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10b_tuned_curve.png", dpi=110)
    plt.close(fig)


def plot_predictions(n=8):
    """TEST images with the true breed and the breed predicted by the tuned network."""
    df = load_index()
    breeds = df.drop_duplicates("label").sort_values("label")["breed"].tolist()
    test_ids = split_ids("test")
    preds = np.load(M2_DIR / "tuned_test_predictions.npy")
    images = np.load(IMAGES_FILE, mmap_mode="r")
    pick = np.random.default_rng(0).choice(len(test_ids), n, replace=False)
    fig, axes = plt.subplots(2, n // 2, figsize=(14, 7))
    for ax, k in zip(axes.ravel(), pick):
        true, pred = breeds[df["label"][test_ids[k]]], breeds[preds[k]]
        ax.imshow(images[test_ids[k]]); ax.axis("off")
        ax.set_title(f"true: {true}\npred: {pred}", fontsize=9, color="green" if true == pred else "red")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_tuned_predictions.png", dpi=110)
    plt.close(fig)


def main(retrain=False):
    final = json.load(open(FINAL_FILE)) if FINAL_FILE.exists() and not retrain else train_final()
    table = write_table(final)
    plot_hyperparameters()
    plot_final_curve(final)
    if (M2_DIR / "tuned_test_predictions.npy").exists() and IMAGES_FILE.exists():
        plot_predictions()
    print(f"tuned {final['model']}: VAL acc {final['val_acc']:.3f}  TEST acc {final['test_acc']:.3f}  TEST F1 {final['test_f1']:.3f}")
    return table


if __name__ == "__main__":
    main()
