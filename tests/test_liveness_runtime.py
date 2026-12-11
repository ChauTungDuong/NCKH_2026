"""Liveness runtime: preprocessing, frame fusion and the ONNX model class."""

import numpy as np
import pytest

from faceguard.core.interfaces import LivenessModel
from faceguard.models.liveness.aggregate import aggregate, prob_to_logit, sigmoid
from faceguard.models.liveness.preprocess import preprocess


def crops(n=3, size=64, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (size, size, 3), dtype=np.uint8) for _ in range(n)]


# ---------- preprocess ----------


def test_preprocess_shape_dtype():
    x = preprocess(crops(4, 90), size=48)
    assert x.shape == (4, 3, 48, 48) and x.dtype == np.float32


def test_preprocess_bgr_to_rgb():
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # pure blue in BGR
    mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    rgb = preprocess([bgr], 16, mean, std, "rgb")
    keep = preprocess([bgr], 16, mean, std, "bgr")
    assert rgb[0, 2].min() == 1.0 and rgb[0, 0].max() == 0.0  # blue ends up in channel 2
    assert keep[0, 0].min() == 1.0 and keep[0, 2].max() == 0.0


def test_preprocess_normalisation():
    gray = np.full((8, 8, 3), 128, dtype=np.uint8)
    x = preprocess([gray], 8, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    assert np.allclose(x, (128 / 255 - 0.5) / 0.5, atol=1e-6)
    raw = preprocess([gray], 8, (0, 0, 0), (1, 1, 1), "bgr", pixel_scale=1.0)
    assert np.allclose(raw, 128.0)


def test_preprocess_rejects_bad_input():
    with pytest.raises(ValueError):
        preprocess([], 8)
    with pytest.raises(ValueError):
        preprocess(crops(1), 8, channel_order="hsv")
    with pytest.raises(ValueError):
        preprocess([np.zeros((8, 8), dtype=np.uint8)], 8)


# ---------- aggregate ----------


def test_sigmoid_is_stable():
    s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert s[0] == 0.0 and s[1] == 0.5 and s[2] == 1.0


@pytest.mark.parametrize("method", ["mean_logit", "median_logit", "mean_prob", "median_prob"])
def test_aggregate_in_unit_interval(method):
    for logits in ([0.3], [-20.0, 30.0, 1.0], [5.0] * 7):
        assert 0.0 <= aggregate(logits, method) <= 1.0


@pytest.mark.parametrize("method", ["mean_logit", "median_logit", "mean_prob", "median_prob"])
def test_aggregate_single_frame_is_sigmoid(method):
    assert aggregate([1.7], method) == pytest.approx(float(sigmoid(1.7)))


def test_aggregate_median_resists_one_outlier():
    logits = [4.0, 4.0, 4.0, 4.0, -30.0]
    assert aggregate(logits, "median_logit") > 0.95
    assert aggregate(logits, "mean_logit") < 0.5


def test_aggregate_rejects_bad_input():
    with pytest.raises(ValueError):
        aggregate([], "mean_logit")
    with pytest.raises(ValueError):
        aggregate([1.0], "max")


def test_prob_logit_round_trip():
    p = np.array([0.01, 0.5, 0.99])
    assert np.allclose(sigmoid(prob_to_logit(p)), p, atol=1e-6)


# ---------- OnnxFas ----------


def make_onnx(path, out_dim=1, weight=None):
    """Tiny network: global average pool over (N,3,S,S), then a linear layer with out_dim."""
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    w = np.asarray(weight if weight is not None else np.ones((3, out_dim)), dtype=np.float32)
    graph = h.make_graph(
        [
            h.make_node("GlobalAveragePool", ["x"], ["pooled"]),
            h.make_node("Flatten", ["pooled"], ["flat"]),
            h.make_node("MatMul", ["flat", "w"], ["y"]),
        ],
        "tiny_fas",
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["N", 3, "S", "S"])],
        [h.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["N", out_dim])],
        [onnx.numpy_helper.from_array(w, "w")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_onnx_fas_contract(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness import REGISTRY, OnnxFas  # noqa: F401

    path = make_onnx(tmp_path / "tiny.onnx")
    model = REGISTRY["onnx_fas"](weights=str(path), input_size=32)
    assert isinstance(model, LivenessModel)
    for n in (1, 5):
        s = model.score(crops(n))
        assert isinstance(s, float) and 0.0 <= s <= 1.0
    assert model.version.startswith("tiny-")


def test_onnx_fas_score_matches_hand_computation(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness import OnnxFas

    path = make_onnx(tmp_path / "tiny.onnx", weight=[[1.0], [0.0], [0.0]])  # logit = channel 0 mean
    model = OnnxFas(str(path), input_size=8, mean=(0, 0, 0), std=(1, 1, 1), pixel_scale=255.0)
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    assert model.frame_logits([white])[0] == pytest.approx(1.0, abs=1e-5)
    assert model.score([white]) == pytest.approx(float(sigmoid(1.0)), abs=1e-5)


def test_onnx_fas_class_logits_output(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness import OnnxFas

    # 3 classes whose logits are 0, 2, 0 for a white image: p(live=1) = e^2 / (e^2 + 2)
    w = [[0.0, 2.0, 0.0]] * 3
    path = make_onnx(tmp_path / "three.onnx", out_dim=3, weight=np.array(w) / 3)
    model = OnnxFas(
        str(path),
        input_size=8,
        mean=(0, 0, 0),
        std=(1, 1, 1),
        output="class_logits",
        live_index=1,
    )
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    p = np.exp(2) / (np.exp(2) + 2)
    assert model.score([white]) == pytest.approx(p, abs=1e-5)


def test_onnx_fas_rejects_bad_setup(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness import OnnxFas

    path = make_onnx(tmp_path / "tiny.onnx")
    with pytest.raises(FileNotFoundError):
        OnnxFas(str(tmp_path / "missing.onnx"))
    with pytest.raises(ValueError):
        OnnxFas(str(path), agg="max")
    with pytest.raises(ValueError):
        OnnxFas(str(path), output="softmax")
    with pytest.raises(ValueError):
        OnnxFas(str(path), input_size=8).score([])


def test_minifasnet_defaults(tmp_path):
    pytest.importorskip("onnxruntime")
    from faceguard.models.liveness import MiniFasNet

    path = make_onnx(tmp_path / "mini.onnx", out_dim=3)
    model = MiniFasNet(str(path))
    assert model.input_size == 80 and model.channel_order == "bgr" and model.pixel_scale == 1.0
    assert 0.0 <= model.score(crops(2)) <= 1.0


def test_registry_has_entries():
    from faceguard.models.liveness import REGISTRY

    assert {"stub", "onnx_fas", "minifasnet"} <= set(REGISTRY)
