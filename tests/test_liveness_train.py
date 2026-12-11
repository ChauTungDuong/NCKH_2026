"""End to end on CPU with tiny data: train -> export -> run in the runtime -> same scores."""

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from faceguard.models.liveness import OnnxFas  # noqa: E402
from faceguard.models.liveness.preprocess import preprocess  # noqa: E402
from faceguard.models.liveness.train import export_onnx, prepare, train  # noqa: E402
from faceguard.models.liveness.train.data.manifest import make_row  # noqa: E402
from faceguard.models.liveness.train.models.build import build_model  # noqa: E402


def make_cache(root, n=24, size=64):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        split = "train" if i < 16 else "val"
        label = i % 2
        base = 140 if label else 90  # a learnable difference: real images are brighter
        img = np.clip(rng.normal(base, 30, (size, size, 3)), 0, 255).astype(np.uint8)
        rel = f"{split}_{i:03d}.png"
        cv2.imwrite(str(root / rel), img)
        rows.append(
            make_row(rel, label, "live" if label else "print", f"id{i // 2}", "t", split=split)
        )
    prepare.write_crops_manifest(rows, root / "manifest_crops.csv")


@pytest.mark.parametrize("model", ["effb0_freq_late"])  # also covers the backbone path
def test_train_export_and_runtime_parity(tmp_path, model):
    data, run = tmp_path / "cache", tmp_path / "run"
    data.mkdir()
    make_cache(data)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"model: {model}\nmodel_args: {{}}\npretrained: false\ninput_size: 64\nepochs: 1\n"
        "batch_size: 4\nlr: 1.0e-3\nworkers: 0\n",
        encoding="utf-8",
    )
    train.main(["--config", str(cfg), "--data", str(data), "--out", str(run), "--max-steps", "3"])
    assert (run / "best.pt").is_file() and (run / "log.csv").is_file()

    onnx_path = tmp_path / "m.onnx"
    export_onnx.main(
        ["--config", str(cfg), "--ckpt", str(run / "best.pt"), "--out", str(onnx_path)]
    )

    # the runtime must reproduce the torch output on the same crops (train/serve parity)
    net = build_model(model, pretrained=False)
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    net.eval()
    crops = [cv2.imread(str(data / f"val_{i:03d}.png")) for i in (16, 17, 18, 19)]
    with torch.no_grad():
        ref = net(torch.from_numpy(preprocess(crops, 64))).reshape(-1).numpy()
    runtime = OnnxFas(str(onnx_path), input_size=64)
    assert np.allclose(runtime.frame_logits(crops), ref, atol=1e-3)
    assert 0.0 <= runtime.score(crops) <= 1.0


def test_balanced_sampler_balances_classes():
    labels = np.array([1] * 10 + [0] * 90)
    idx = list(train.balanced_sampler(labels))
    drawn = labels[idx]
    assert 0.35 < drawn.mean() < 0.65


def test_ema_tracks_weights():
    net = torch.nn.Linear(2, 1)
    ema = train.EMA(net, decay=0.5)
    before = ema.model.weight.clone()
    with torch.no_grad():
        net.weight.add_(1.0)
    ema.update(net)
    assert torch.allclose(ema.model.weight, before + 0.5, atol=1e-6)
