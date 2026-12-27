"""Matching, classification metrics and per-tray count metrics."""
from __future__ import annotations

import numpy as np

from .features import extract_features
from .renderer import GRADES, GRADE_INDEX, Tray
from .segmentation import background_colour, segment_kernels


def extract_tray(tray: Tray):
    """Segment one tray and match components to ground-truth kernels.

    Returns (features, true_labels, components, matched_kernel_idx).
    Matching is greedy by centroid distance (max 22 px). Unmatched
    ground-truth kernels are misses; unmatched components are false
    positives. Both are reported by :func:`detection_stats`.
    """
    components = segment_kernels(tray.image)
    bg = background_colour(tray.image)
    grey = tray.image.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    gy, gx = np.gradient(grey)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    pairs = []
    for ci, comp in enumerate(components):
        for ki, kernel in enumerate(tray.kernels):
            dist = float(np.hypot(comp.centroid[0] - kernel.centre[0],
                                  comp.centroid[1] - kernel.centre[1]))
            if dist <= 22.0:
                pairs.append((dist, ci, ki))
    pairs.sort()
    used_c, used_k, match = set(), set(), {}
    for _dist, ci, ki in pairs:
        if ci not in used_c and ki not in used_k:
            used_c.add(ci)
            used_k.add(ki)
            match[ci] = ki

    feats, labels, matched = [], [], []
    for ci, comp in enumerate(components):
        feats.append(extract_features(tray.image, comp, bg=bg, grad=grad))
        if ci in match:
            labels.append(GRADE_INDEX[tray.kernels[match[ci]].grade])
            matched.append(match[ci])
        else:
            labels.append(-1)
            matched.append(-1)
    x = np.array(feats) if feats else np.zeros((0, 25))
    return x, np.array(labels, dtype=int), components, matched


def build_dataset(trays: list[Tray]):
    """Feature matrix + labels over many trays (matched kernels only),
    plus per-tray records needed for count metrics."""
    xs, ys, records = [], [], []
    for tray in trays:
        x, y, components, matched = extract_tray(tray)
        keep = y >= 0
        if keep.any():
            xs.append(x[keep])
            ys.append(y[keep])
        records.append({
            "x": x, "y": y, "n_components": len(components),
            "n_truth": len(tray.kernels),
            "truth_counts": np.array([tray.grade_counts[g] for g in GRADES]),
        })
    x_all = np.vstack(xs) if xs else np.zeros((0, 25))
    y_all = np.concatenate(ys) if ys else np.zeros(0, dtype=int)
    return x_all, y_all, records


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int = 5) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, len(GRADES))
    per_grade = {}
    f1s = []
    for i, grade in enumerate(GRADES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1s.append(f1)
        per_grade[grade] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "support": int(cm[i, :].sum()),
        }
    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_grade": per_grade,
        "confusion_matrix": cm.tolist(),
        "n_kernels": int(len(y_true)),
    }


def detection_stats(records: list[dict]) -> dict:
    truth = sum(r["n_truth"] for r in records)
    detected = sum(int((r["y"] >= 0).sum()) for r in records)
    false_pos = sum(int((r["y"] < 0).sum()) for r in records)
    return {
        "truth_kernels": int(truth),
        "matched": int(detected),
        "missed": int(truth - detected),
        "false_positives": int(false_pos),
        "detection_rate": round(detected / truth, 4) if truth else 0.0,
    }


def count_metrics(records: list[dict], predict_fn) -> dict:
    """Per-tray, per-grade count error using predicted grades for every
    segmented component (misses and false positives included)."""
    abs_err = np.zeros(len(GRADES))
    total_abs_err = 0.0
    for record in records:
        pred_counts = np.zeros(len(GRADES), dtype=int)
        if len(record["x"]):
            for p in predict_fn(record["x"]).tolist():
                pred_counts[p] += 1
        err = np.abs(pred_counts - record["truth_counts"])
        abs_err += err
        total_abs_err += float(err.sum())
    n = max(len(records), 1)
    return {
        "count_mae_per_grade": {g: round(float(abs_err[i] / n), 4)
                                for i, g in enumerate(GRADES)},
        "count_mae_total_per_tray": round(total_abs_err / n, 4),
        "n_trays": len(records),
    }
