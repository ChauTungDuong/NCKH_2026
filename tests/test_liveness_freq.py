"""Frequency layers and model zoo (needs torch; skipped on the CI image)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from faceguard.models.liveness.train.models.build import MODEL_NAMES, build_model  # noqa: E402
from faceguard.models.liveness.train.models.freq import (  # noqa: E402
    FreqStem,
    HaarDWT,
    SRMConv,
)


def test_srm_flat_image_gives_zero_with_replicate_pad():
    x = torch.full((1, 3, 32, 32), 0.7)
    assert SRMConv("replicate")(x).abs().max() < 1e-6
    assert SRMConv("replicate")(x).shape == (1, 9, 32, 32)


def test_srm_zero_pad_keeps_interior_zero():
    y = SRMConv("zeros")(torch.full((1, 3, 32, 32), 0.7))
    assert y[:, :, 4:-4, 4:-4].abs().max() < 1e-6  # only the 2-pixel border responds


def test_srm_detects_checkerboard_noise():
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, ::2, ::2] = 1.0  # high-frequency pattern
    assert SRMConv()(x)[:, :, 6:-6, 6:-6].abs().mean() > 0.1


def test_haar_flat_image_has_no_high_band():
    x = torch.full((1, 3, 16, 16), 0.5)
    y = HaarDWT("high")(x)
    assert y.shape == (1, 9, 8, 8) and y.abs().max() < 1e-6
    assert HaarDWT("all")(x).shape == (1, 12, 8, 8)


def test_haar_is_energy_preserving():
    x = torch.randn(1, 3, 16, 16)
    energy_in = (x**2).sum()
    energy_out = (HaarDWT("all")(x) ** 2).sum()
    assert energy_out == pytest.approx(float(energy_in), rel=1e-5)  # orthonormal transform


def test_frozen_filters_are_not_trainable():
    for layer in (SRMConv(), HaarDWT()):
        assert not any(p.requires_grad for p in layer.parameters())


@pytest.mark.parametrize("kind,ch,scale", [("srm", 9, 1), ("haar", 9, 2), ("both", 18, 2)])
def test_freq_stem_shapes(kind, ch, scale):
    stem = FreqStem(kind)
    y = stem(torch.randn(2, 3, 32, 32))
    assert stem.out_channels == ch and stem.scale == scale
    assert y.shape == (2, ch, 32 // scale, 32 // scale)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_output_one_logit_per_image(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        y = model(torch.randn(2, 3, 64, 64))
    assert y.shape == (2, 1) and torch.isfinite(y).all()


def test_unknown_model():
    with pytest.raises(KeyError):
        build_model("nope")


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from faceguard.models.liveness.train.tools.check_export import export_onnx

    model = build_model("effb0_freq_late", pretrained=False).eval()
    path = tmp_path / "m.onnx"
    export_onnx(model, path, size=64)
    x = np.random.default_rng(0).standard_normal((3, 3, 64, 64)).astype("f4")
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy().reshape(-1)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": x})[0].reshape(-1)
    assert np.abs(out - ref).max() < 1e-3
