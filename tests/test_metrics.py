"""Small examples computed by hand (see the comments)."""

import pytest

from eval.metrics import (
    choose_threshold,
    classification_report,
    pad_metrics,
    verification_metrics,
)


def test_classification_report():
    # TP=3, FN=1, FP=1, TN=5
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    r = classification_report(y_true, y_pred, positive_label=1)
    assert r["accuracy"] == pytest.approx(0.8)
    assert r["precision"] == pytest.approx(3 / 4)
    assert r["recall"] == pytest.approx(3 / 4)
    assert r["f1"] == pytest.approx(3 / 4)


# 10 samples: 4 bona fide, 3 print attacks, 3 replay attacks.
PAD_SCORES = [0.9, 0.8, 0.7, 0.4, 0.6, 0.2, 0.1, 0.45, 0.3, 0.05]
PAD_LABELS = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
PAD_TYPES = ["", "", "", "", "print", "print", "print", "replay", "replay", "replay"]


def test_pad_metrics_at_threshold_half():
    # threshold 0.5: bona fide 0.4 rejected -> BPCER = 1/4
    # print: only 0.6 accepted -> 1/3; replay: none accepted -> 0 ; APCER_max = 1/3
    # ACER = (1/3 + 1/4) / 2 = 7/24 ; FAR = 1/6, HTER = (1/6 + 1/4) / 2 = 5/24
    # AUC: 22 of 24 (bona fide, attack) pairs ordered correctly = 11/12
    m = pad_metrics(PAD_SCORES, PAD_LABELS, PAD_TYPES, threshold=0.5)
    assert m["apcer"] == pytest.approx({"print": 1 / 3, "replay": 0.0})
    assert m["apcer_max"] == pytest.approx(1 / 3)
    assert m["bpcer"] == pytest.approx(0.25)
    assert m["acer"] == pytest.approx(7 / 24)
    assert m["hter"] == pytest.approx(5 / 24)
    assert m["auc"] == pytest.approx(11 / 12)


# Sorted by score: G G I G G I I G I I  (G = genuine, I = impostor, 5 each)
VER_SCORES = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05]
VER_LABELS = [1, 1, 0, 1, 1, 0, 0, 1, 0, 0]


def test_verification_metrics():
    # At threshold 0.55: TAR = 4/5, FAR = 1/5 -> FRR = 1/5 = FAR -> EER = 0.2
    # AUC = (5 + 5 + 4 + 4 + 2) / 25 = 0.8
    # FAR <= 1e-2 (and 1e-3) with 5 impostors means FAR = 0 -> best TAR = 2/5 at thr 0.85
    m = verification_metrics(VER_SCORES, VER_LABELS)
    assert m["eer"] == pytest.approx(0.2)
    assert m["eer_threshold"] == pytest.approx(0.55)
    assert m["auc"] == pytest.approx(0.8)
    assert m["tar_at_far"]["0.01"]["tar"] == pytest.approx(0.4)
    assert m["tar_at_far"]["0.01"]["threshold"] == pytest.approx(0.85)
    assert m["tar_at_far"]["0.001"]["tar"] == pytest.approx(0.4)


def test_perfect_separation():
    m = verification_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert m["eer"] == 0.0 and m["auc"] == 1.0


def test_choose_threshold_bpcer():
    # 4 bona fide scores 0.4 0.7 0.8 0.9; target 25% -> may reject 1 -> threshold 0.7
    t = choose_threshold(PAD_SCORES, PAD_LABELS, target=0.25, kind="bpcer")
    assert t == pytest.approx(0.7)
    # target 0 -> reject none -> threshold = lowest bona fide score
    assert choose_threshold(PAD_SCORES, PAD_LABELS, target=0.0, kind="bpcer") == pytest.approx(0.4)


def test_choose_threshold_far():
    # 6 attacks; target FAR 1/6 -> may accept 1 attack (0.6) -> threshold just above 0.45
    t = choose_threshold(PAD_SCORES, PAD_LABELS, target=1 / 6, kind="far")
    assert 0.45 < t <= 0.6
    # target 0 -> accept none -> threshold above the highest attack score (0.6)
    t0 = choose_threshold(PAD_SCORES, PAD_LABELS, target=0.0, kind="far")
    assert 0.6 < t0 <= 0.7
