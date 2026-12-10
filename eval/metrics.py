"""Evaluation metrics (numpy only). Owner: Duong.

Conventions: scores are "higher = more positive" (more live / more similar);
labels are 1 = positive (bona fide / genuine pair), 0 = negative (attack / impostor pair).
"""

import numpy as np


def _div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def classification_report(y_true, y_pred, positive_label=1) -> dict[str, float]:
    """Accuracy, precision, recall, F1 for one positive class.

    accuracy  = (TP + TN) / N
    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    f1        = 2 * precision * recall / (precision + recall)
    A zero denominator gives 0.0.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos_t, pos_p = y_true == positive_label, y_pred == positive_label
    tp = float(np.sum(pos_t & pos_p))
    fp = float(np.sum(~pos_t & pos_p))
    fn = float(np.sum(pos_t & ~pos_p))
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return {
        "accuracy": _div(float(np.sum(y_true == y_pred)), len(y_true)),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
    }


def roc_curve(scores, labels):
    """ROC points for the rule "accept if score >= threshold".

    Returns (fpr, tpr, thresholds), thresholds descending, first point = (0, 0, +inf).
    TPR = accepted positives / positives, FPR = accepted negatives / negatives.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tps, fps = np.cumsum(y == 1), np.cumsum(y == 0)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]  # last index of each distinct score
    n_pos, n_neg = max(int(tps[-1]), 1), max(int(fps[-1]), 1)
    tpr = np.r_[0.0, tps[last] / n_pos]
    fpr = np.r_[0.0, fps[last] / n_neg]
    return fpr, tpr, np.r_[np.inf, s[last]]


def _auc(fpr, tpr) -> float:
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))  # trapezoid rule


def verification_metrics(scores, labels, far_levels=(1e-2, 1e-3)) -> dict:
    """ROC, AUC, EER and TAR at fixed FAR for a verification (genuine vs impostor) task.

    FAR = FPR = impostor pairs accepted / impostor pairs; TAR = TPR = genuine accepted / genuine.
    AUC = area under the ROC (trapezoid rule) = P(genuine score > impostor score).
    EER: the point where FAR = FRR (FRR = 1 - TAR); we take the ROC point with the smallest
         |FAR - FRR| and report (FAR + FRR) / 2 there.
    TAR@FAR=f: the highest TAR among thresholds with FAR <= f, with that threshold.
    Returns keys: fpr, tpr, thresholds (lists), auc, eer, eer_threshold, tar_at_far
    ({"0.01": {"tar":..., "threshold":...}, ...}).
    """
    fpr, tpr, thr = roc_curve(scores, labels)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    tar_at_far = {}
    for far in far_levels:
        ok = np.where(fpr <= far)[0]
        j = ok[np.argmax(tpr[ok])]  # first max = highest threshold among ties
        tar_at_far[f"{far:g}"] = {"tar": float(tpr[j]), "threshold": float(thr[j])}
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thr.tolist(),
        "auc": _auc(fpr, tpr),
        "eer": float((fpr[i] + fnr[i]) / 2),
        "eer_threshold": float(thr[i]),
        "tar_at_far": tar_at_far,
    }


def pad_metrics(scores, labels, attack_types, threshold: float) -> dict:
    """Presentation-attack-detection metrics (ISO/IEC 30107-3). label 1 = bona fide (real).

    A sample is classified bona fide when score >= threshold.
    APCER[type] = attacks of that type classified bona fide / attacks of that type
    APCER_max   = max over attack types (worst case)
    BPCER       = bona fide classified as attack / bona fide
    ACER        = (APCER_max + BPCER) / 2
    HTER        = (FAR + FRR) / 2, FAR = all attacks accepted / all attacks, FRR = BPCER
    AUC         = P(bona fide score > attack score)
    ``attack_types`` has one entry per sample (ignored where label == 1).
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    types = np.asarray(attack_types, dtype=object)
    accepted = scores >= threshold
    bona, attack = labels == 1, labels == 0
    apcer = {
        str(t): float(accepted[attack & (types == t)].mean())
        for t in sorted(set(types[attack].tolist()))
    }
    apcer_max = max(apcer.values()) if apcer else 0.0
    bpcer = float((~accepted[bona]).mean()) if bona.any() else 0.0
    far = float(accepted[attack].mean()) if attack.any() else 0.0
    fpr, tpr, _ = roc_curve(scores, labels)
    return {
        "threshold": float(threshold),
        "apcer": apcer,
        "apcer_max": apcer_max,
        "bpcer": bpcer,
        "acer": (apcer_max + bpcer) / 2,
        "hter": (far + bpcer) / 2,
        "auc": _auc(fpr, tpr),
    }


def choose_threshold(scores, labels, target: float, kind: str = "bpcer") -> float:
    """Pick a threshold on a validation set for a target error rate.

    kind="bpcer": the HIGHEST threshold with BPCER <= target
                  (BPCER = positives with score < threshold / positives). Strictest on attacks.
    kind="far":   the LOWEST threshold with FAR <= target
                  (FAR = negatives with score >= threshold / negatives). Keeps the most positives.
    Accept rule everywhere: score >= threshold.
    """
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    if kind == "bpcer":
        pos = np.sort(scores[labels == 1])  # ascending
        k = int(np.floor(target * len(pos)))  # how many positives we may reject
        return float(pos[min(k, len(pos) - 1)])
    if kind == "far":
        neg = np.sort(scores[labels == 0])[::-1]  # descending
        k = int(np.floor(target * len(neg)))  # how many negatives we may accept
        if k >= len(neg):
            return float(scores.min())
        return float(np.nextafter(neg[k], np.inf))  # just above the first negative to reject
    raise ValueError("kind must be 'bpcer' or 'far'")
