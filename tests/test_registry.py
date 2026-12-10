import copy

import pytest

from faceguard.core.registry import build_pipeline, build_sinks, create, load_config
from faceguard.core.timing import Timer
from faceguard.models import liveness


def cfg_with(**changes):
    cfg = copy.deepcopy(load_config("configs/default.yaml"))
    for key, value in changes.items():
        section, _, field = key.partition("__")
        if field:
            cfg[section][field] = value
        else:
            cfg[key] = value
    return cfg


def test_default_config_is_valid_and_builds():
    pipe = build_pipeline(load_config("configs/default.yaml"), sinks=[])
    assert len(pipe.gallery) == 0 or len(pipe.gallery) > 0  # builds without error


def test_unknown_component_name_lists_choices():
    with pytest.raises(KeyError, match="stub"):
        create(liveness.REGISTRY, {"name": "does_not_exist"})


def test_seed_is_injected_only_when_accepted():
    a = create(liveness.REGISTRY, {"name": "stub", "mode": "random"}, seed=5)
    b = create(liveness.REGISTRY, {"name": "stub", "mode": "random"}, seed=5)
    assert a.score([]) == b.score([])
    # config value wins over the global seed
    c = create(liveness.REGISTRY, {"name": "stub", "mode": "random", "seed": 6}, seed=5)
    assert c.score([]) != a.score([])


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"pipeline__min_frames": 99}, "min_frames"),
        ({"pipeline__timeout_s": 0}, "timeout_s"),
        ({"decision__delta_l": -0.1}, "delta"),
        ({"decision__tau_l": 0.99}, "tau_l"),
        ({"sinks": [{"name": "email"}]}, "unknown sink"),
        ({"liveness": {"mode": "constant"}}, "liveness: missing 'name'"),
    ],
)
def test_validate_config_rejects_bad_values(bad, message, tmp_path):
    import yaml

    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg_with(**bad)))
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_missing_keys_reported_together(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("seed: 0\n")
    with pytest.raises(ValueError) as e:
        load_config(path)
    assert "missing key: detector" in str(e.value) and "missing key: sinks" in str(e.value)


def test_no_server_drops_http_sink():
    cfg = load_config("configs/default.yaml")
    names = [type(s).__name__ for s in build_sinks(cfg, no_server=True)]
    assert "HttpSink" not in names and "ConsoleSink" in names
    assert "HttpSink" in [type(s).__name__ for s in build_sinks(cfg)]


def test_timer_means_per_call():
    timer = Timer()
    for _ in range(3):
        with timer.measure("a"):
            pass
    assert len(timer.samples["a"]) == 3 and timer.mean_ms()["a"] >= 0
    timer.reset()
    assert timer.mean_ms() == {}
