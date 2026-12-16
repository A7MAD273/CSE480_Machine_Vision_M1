"""Evaluation metrics (from scratch, NumPy only).

y = true labels, p = predicted labels (both arrays of length N).

accuracy
    = (number of correct predictions) / N

confusion matrix C (n_classes x n_classes)
    C[t, p] = number of images whose TRUE class is t and that were PREDICTED as p
    The diagonal C[c, c] holds the correct predictions of class c.

per-class precision and recall
    precision_c = C[c, c] / (column c sum)  -> of everything predicted as c, how much was really c
    recall_c    = C[c, c] / (row c sum)     -> of all real c images, how many we found

F1_c = 2 * P * R / (P + R)   (0 when P + R = 0)

macro-F1 = average of F1_c over the 37 classes (every breed counts the same).
"""
import numpy as np


def accuracy(y, p):
    """Fraction of predictions that are correct."""
    y = np.asarray(y)
    p = np.asarray(p)
    is_correct = (y == p)          # array of True / False
    return float(np.mean(is_correct))   # mean of True/False = fraction of True


def confusion_matrix(y, p, n_classes):
    """C[t, p] = how many images of true class t were predicted as class p."""
    y = np.asarray(y)
    p = np.asarray(p)
    C = np.zeros((n_classes, n_classes), dtype=np.int64)
    # Add 1 to the cell (true, predicted) for every image.
    for true_class, predicted_class in zip(y, p):
        C[true_class, predicted_class] += 1
    return C


def safe_divide(numerator, denominator):
    """numerator / denominator element by element, giving 0 where denominator is 0."""
    result = np.zeros_like(numerator, dtype=np.float64)
    nonzero = denominator > 0
    result[nonzero] = numerator[nonzero] / denominator[nonzero]
    return result


def macro_f1(y, p, n_classes):
    """Average F1 score over all classes."""
    C = confusion_matrix(y, p, n_classes)

    true_positives = np.diag(C).astype(np.float64)   # C[c, c] for every class c
    predicted_as_class = C.sum(axis=0)               # column sums
    really_in_class = C.sum(axis=1)                  # row sums

    precision = safe_divide(true_positives, predicted_as_class)
    recall = safe_divide(true_positives, really_in_class)
    f1 = safe_divide(2 * precision * recall, precision + recall)

    return float(f1.mean())
