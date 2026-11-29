"""demo.py corruptions: right shape and range, and stronger severity means a larger change (no models needed)."""
import numpy as np

from demo import CORRUPTIONS, corrupt


def test_corruptions_shape_range_and_severity():
    x = np.random.default_rng(1).random((224, 224, 3), dtype=np.float32)
    for name in CORRUPTIONS:
        change = []
        for s in range(1, 6):
            y = corrupt(x, name, s)
            assert y.shape == x.shape and y.dtype == np.float32 and 0 <= y.min() and y.max() <= 1, name
            change.append(np.abs(y - x).mean())
        assert change[0] < change[4], (name, change)
