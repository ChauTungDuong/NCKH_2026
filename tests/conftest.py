import numpy as np
import pytest


@pytest.fixture
def frame():
    """A random 480x640 BGR uint8 image (no real faces in the repo tests)."""
    return np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
