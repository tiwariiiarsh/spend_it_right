import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import bootstrap_gain, coverage, mae


def test_mae_and_coverage():
    assert mae([1, -1], 0.0) == 1
    assert coverage([0, 1, 5], 0, 1) == 2 / 3


def test_perfect_model_is_a_clear_win():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    gain, low, high = bootstrap_gain(y, 0.0, y, ["a", "a", "b", "b"])
    assert gain == 1.5 and low > 0 and high >= low
