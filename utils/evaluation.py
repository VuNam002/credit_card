import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, x_test, y_test, threshold = 0.5):
    # Xac suat la fraud
    y_proba = model.predict_proba(x_test)[:, 1]
    # Doi xac suat theo nguong
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "threshold": threshold,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics

def print_report(model, x_test, y_test, threshold = 0.5):
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    print(classification_report(y_test, y_pred, digits=3))

def find_threshold(model, x_val, y_val, min_recall=None):
    # Xac suat fraud tren tap val (model da fit tren train)
    proba = model.predict_proba(x_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    precision, recall = precision[:-1], recall[:-1]

    if min_recall is None:
        score = 2 * precision * recall / (precision + recall + 1e-12)
    else:
        score = np.where(recall >= min_recall, precision, -1.0)

    best = int(np.argmax(score))
    return float(thresholds[best]), float(precision[best]), float(recall[best])