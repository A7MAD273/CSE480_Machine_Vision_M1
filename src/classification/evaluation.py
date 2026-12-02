"""Evaluation metrics (from scratch).

accuracy  = (# correct) / N
confusion matrix C[t, p] = # images of true class t predicted as p
per-class precision_c = C[c,c] / sum_t C[t,c],  recall_c = C[c,c] / sum_p C[c,p]
F1_c = 2 P R / (P + R)   (0 when P + R = 0)
macro-F1 = mean over the 37 classes of F1_c  (every breed weighs the same)
"""
import numpy as np


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def confusion_matrix(y, p, n_classes):
    C = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(C, (np.asarray(y), np.asarray(p)), 1)
    return C


def macro_f1(y, p, n_classes):
    C = confusion_matrix(y, p, n_classes)
    tp = np.diag(C).astype(np.float64)
    prec = np.divide(tp, C.sum(0), out=np.zeros_like(tp), where=C.sum(0) > 0)
    rec = np.divide(tp, C.sum(1), out=np.zeros_like(tp), where=C.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return float(f1.mean())
