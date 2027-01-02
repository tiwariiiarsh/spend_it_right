import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assistant import numbers, read_brief, rupees, safe_reply  # noqa: E402


def test_budget_formats():
    assert rupees("Cut the budget to ₹6,00,000") == 600_000
    assert rupees("budget 6 lakh") == 600_000


def test_brief_limits(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    new = read_brief("avoid violent games, remove 'Ghost'", {"budget": 1_000_000})
    assert new["exclude_shooters"] and new["exclude_creators"] == ["Ghost"]


def test_no_new_numbers(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert numbers("Rs 3,00,000") == {300000.0}
    assert safe_reply("why?", "views 100") == "views 100"
