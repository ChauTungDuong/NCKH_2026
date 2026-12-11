"""Liveness data pipeline: manifests, identity splits, crop cache, augmentation."""

import json

import cv2
import numpy as np
import pytest

from faceguard.core.registry import create, load_config
from faceguard.models import detection
from faceguard.models.liveness.train import prepare
from faceguard.models.liveness.train.data import augment, celeba_spoof, self_collected, splits
from faceguard.models.liveness.train.data.manifest import (
    make_row,
    read_manifest,
    summarize,
    write_manifest,
)


def write_img(path, seed=0, size=(120, 100)):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cv2.imwrite(str(path), rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def label_vec(spoof_type):
    vec = [0] * 44
    vec[40] = spoof_type
    vec[43] = 0 if spoof_type == 0 else 1
    return vec


@pytest.fixture
def fake_celeba(tmp_path):
    """3 identities x (live, print, replay, mask) in train, 2 identities in test."""
    labels = {"train": {}, "test": {}}
    n = 0
    for split, ids in (("train", ["100", "101", "102"]), ("test", ["200", "201"])):
        for ident in ids:
            for kind, stype in (("live", 0), ("spoof", 1), ("spoof", 9), ("spoof", 10)):
                rel = f"Data/{split}/{ident}/{kind}/{n:06d}.jpg"
                write_img(tmp_path / rel, seed=n)
                (tmp_path / rel).with_name(f"{n:06d}_BB.txt").write_text("40 30 100 120 0.99")
                labels[split][rel] = label_vec(stype)
                n += 1
    meta = tmp_path / "metas" / "intra_test"
    meta.mkdir(parents=True)
    for split, d in labels.items():
        (meta / f"{split}_label.json").write_text(json.dumps(d))
    return tmp_path


# ---------- manifest ----------


def test_manifest_round_trip(tmp_path):
    rows = [
        make_row("a.jpg", 1, "live", "p1", "self", split="train"),
        make_row("b.jpg", 0, "print", "p1", "self", split="train"),
    ]
    write_manifest(rows, tmp_path / "m.csv")
    back = read_manifest(tmp_path / "m.csv")
    assert [r["path"] for r in back] == ["a.jpg", "b.jpg"]
    assert summarize(back) == {"train": {"live": 1, "print": 1}}


def test_manifest_rejects_bad_rows():
    with pytest.raises(ValueError):
        make_row("a.jpg", 0, "", "p1", "self")  # an attack needs a type
    with pytest.raises(ValueError):
        make_row("a.jpg", 1, "live", "", "self")  # identity required
    with pytest.raises(ValueError):
        make_row("a.jpg", 1, "live", "p", "self", split="dev")


def test_manifest_is_readable_by_eval(tmp_path):
    from eval.common import read_rows

    write_manifest([make_row("a.jpg", 0, "replay", "p1", "self")], tmp_path / "m.csv")
    (row,) = read_rows(str(tmp_path / "m.csv"))
    assert row["label"] == "0" and row["attack_type"] == "replay" and row["identity"] == "p1"


# ---------- CelebA-Spoof ----------


def test_celeba_converter_groups_and_scope(fake_celeba):
    rows = celeba_spoof.build_rows(fake_celeba)
    kinds = {r["attack_type"] for r in rows}
    assert kinds == {"live", "print", "replay"}  # the 3D mask rows are dropped
    assert {r["split"] for r in rows} == {"train", "test"}
    assert all(r["identity"] in {"100", "101", "102", "200", "201"} for r in rows)
    assert all((r["label"] == 1) == (r["attack_type"] == "live") for r in rows)
    with_masks = celeba_spoof.build_rows(fake_celeba, keep_groups=("print", "replay", "mask"))
    assert len(with_masks) > len(rows)


def test_celeba_converter_catches_wrong_label_indices():
    vec = label_vec(1)
    vec[43] = 0  # says "live" while spoof type says "photo"
    with pytest.raises(ValueError, match="contradicts"):
        celeba_spoof.rows_from_labels({"Data/train/1/spoof/0.jpg": vec}, "train")


def test_celeba_subsample_caps_each_bucket(fake_celeba):
    rows = celeba_spoof.build_rows(fake_celeba)
    small = celeba_spoof.subsample(rows, per_class=2, seed=0)
    assert max(summarize(small)[s][t] for s in ("train", "test") for t in ("live", "print")) <= 2
    assert small == celeba_spoof.subsample(rows, per_class=2, seed=0)


# ---------- self-collected + splits ----------


def test_self_collected_and_common_identity_split(tmp_path):
    for kind in ("live", "print", "replay"):
        for k, person in enumerate([f"p{i:02d}" for i in range(10)]):
            write_img(tmp_path / kind / person / "a.jpg", seed=k)
    rows = self_collected.build_rows(tmp_path, capture_device="webcam")
    assert len(rows) == 30 and {r["capture_device"] for r in rows} == {"webcam"}
    rows = splits.assign_splits(rows, (0.6, 0.2, 0.2), seed=0)
    splits.check_no_leakage(rows)
    # a person's real and fake images stay together
    by_person = {}
    for r in rows:
        by_person.setdefault(r["identity"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_person.values())
    assert {r["split"] for r in rows} == {"train", "val", "test"}


def test_split_matches_make_splits_script():
    from data.make_splits import split_identities as reference

    ids = [f"id{i}" for i in range(17)]
    ours = splits.split_identities(ids, (0.7, 0.1, 0.2), seed=3)
    assert ours == reference(ids, (0.7, 0.1, 0.2), 3)


def test_carve_val_keeps_test_and_by_identity(fake_celeba):
    rows = splits.carve_val(celeba_spoof.build_rows(fake_celeba), val_frac=0.34, seed=0)
    splits.check_no_leakage(rows)
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    assert {r["identity"] for r in rows if r["split"] == "test"} == {"200", "201"}


def test_check_no_leakage_detects_overlap():
    rows = [
        make_row("a", 1, "live", "p1", "self", split="train"),
        make_row("b", 0, "print", "p1", "self", split="test"),
    ]
    with pytest.raises(ValueError, match="several splits"):
        splits.check_no_leakage(rows)


# ---------- prepare ----------


def test_prepare_writes_crops_with_pipeline_cropper(fake_celeba, tmp_path):
    cfg = load_config("configs/default.yaml")
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], 0)
    rows = splits.carve_val(celeba_spoof.build_rows(fake_celeba), 0.34)
    out = tmp_path / "cache"
    new_rows, skipped = prepare.prepare(rows, fake_celeba, out, cropper, "dataset")
    assert skipped == 0 and len(new_rows) == len(rows)
    img = cv2.imread(str(out / new_rows[0]["path"]))
    assert img.shape == (cfg["cropper"]["fas_size"],) * 2 + (3,)
    prepare.write_crops_manifest(new_rows, out / "manifest_crops.csv")
    assert len(read_manifest(out / "manifest_crops.csv")) == len(rows)


def test_prepare_counts_skipped(fake_celeba, tmp_path):
    cfg = load_config("configs/default.yaml")
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], 0)
    rows = celeba_spoof.build_rows(fake_celeba)
    (fake_celeba / rows[0]["path"]).with_name(
        (fake_celeba / rows[0]["path"]).stem + "_BB.txt"
    ).unlink()
    new_rows, skipped = prepare.prepare(rows, fake_celeba, tmp_path / "c", cropper, "dataset")
    assert skipped == 1 and len(new_rows) == len(rows) - 1


def test_dataset_bbox_scaling():
    frame = np.zeros((448, 896, 3), dtype=np.uint8)  # 2x taller, 4x wider than 224
    p = prepare.face_from_bbox(0, 0, 1, 1)
    assert p.kps.shape == (5, 2)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "x.jpg"
        (Path(d) / "x_BB.txt").write_text("10 20 30 40 0.9")
        f = prepare.dataset_face(img, frame)
    assert list(f.bbox) == [40.0, 40.0, 160.0, 120.0]  # x*4, y*2, (x+w)*4, (y+h)*2


# ---------- augmentation ----------


def img64(seed=0):
    return np.random.default_rng(seed).integers(40, 215, (64, 64, 3), dtype=np.uint8)


def test_augment_keeps_shape_dtype_and_is_seeded():
    a = augment.augment(img64(), np.random.default_rng(5))
    b = augment.augment(img64(), np.random.default_rng(5))
    assert a.shape == (64, 64, 3) and a.dtype == np.uint8 and np.array_equal(a, b)
    assert not np.array_equal(a, augment.augment(img64(), np.random.default_rng(6)))


@pytest.mark.parametrize("name", sorted(augment.ATTACK_OPS))
def test_attack_ops_change_image_but_not_format(name):
    out = augment.ATTACK_OPS[name](img64(), np.random.default_rng(1))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert not np.array_equal(out, img64())


def test_moire_adds_periodic_high_frequency_energy():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = augment.moire(flat, np.random.default_rng(0)).astype(np.float32).mean(axis=2)
    spec = np.abs(np.fft.fft2(out - out.mean()))
    assert spec.max() > 10 * np.median(spec)  # a sharp spectral peak, as real moire has


def test_synthetic_attack_kinds():
    for kind in ("replay", "print"):
        out, got = augment.synthetic_attack(img64(), np.random.default_rng(2), kind)
        assert got == kind and out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert augment.synthetic_attack(img64(), np.random.default_rng(3))[1] in ("replay", "print")


def test_crop_dataset(fake_celeba, tmp_path):
    pytest.importorskip("torch")
    from faceguard.models.liveness.train.data.dataset import CropDataset

    cfg = load_config("configs/default.yaml")
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], 0)
    rows = splits.carve_val(celeba_spoof.build_rows(fake_celeba), 0.34)
    out = tmp_path / "cache"
    new_rows, _ = prepare.prepare(rows, fake_celeba, out, cropper, "dataset")
    prepare.write_crops_manifest(new_rows, out / "manifest_crops.csv")
    ds = CropDataset(out, "train", size=64, train=True, synth_p=1.0)
    x, y, i = ds[0]
    assert x.shape == (3, 64, 64) and y.item() in (0.0, 1.0)
    live_idx = int(np.where(ds.labels == 1)[0][0])
    assert ds[live_idx][1].item() == 0.0  # synth_p=1 turned the live image into an attack
    plain = CropDataset(out, "train", size=64, train=False, synth_p=1.0)
    assert plain[live_idx][1].item() == 1.0  # never altered when not training


def test_resolve_leakage_keeps_train_and_reports():
    rows = [
        make_row("a", 1, "live", "p1", "d", split="train"),
        make_row("b", 0, "print", "p1", "d", split="test"),  # same person leaked into test
        make_row("c", 1, "live", "p2", "d", split="test"),
        make_row("d", 1, "live", "p1", "other", split="test"),  # other dataset: not the same person
    ]
    kept, leaked = splits.resolve_leakage(rows)
    assert leaked == [("d", "p1")]
    assert sorted(r["path"] for r in kept) == ["a", "c", "d"]
    splits.check_no_leakage(kept)
    assert splits.resolve_leakage(kept) == (kept, [])


def test_prepare_parallel_matches_sequential(fake_celeba, tmp_path):
    rows = celeba_spoof.build_rows(fake_celeba)
    cfg = load_config("configs/default.yaml")
    cropper = create(detection.CROPPER_REGISTRY, cfg["cropper"], 0)
    seq, s0 = prepare.prepare(rows, fake_celeba, tmp_path / "a", cropper, "dataset")
    par, s1 = prepare.prepare_parallel(
        rows, fake_celeba, tmp_path / "b", "configs/default.yaml", "dataset", workers=2
    )
    assert seq == par and s0 == s1 == 0  # same rows, same order
    a = cv2.imread(str(tmp_path / "a" / seq[3]["path"]))
    b = cv2.imread(str(tmp_path / "b" / par[3]["path"]))
    assert np.array_equal(a, b)
