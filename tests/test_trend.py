import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "trend"))
from scout import hits, terms  # noqa: E402


def test_terms_drop_generic_words():
    assert terms("BEST Minecraft #shorts viral") == {"minecraft"}


def test_hits():
    growth = pd.Series(range(100))
    assert hits(growth, growth) == 10
    assert hits(-growth, growth) == 0
