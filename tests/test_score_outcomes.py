import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.score_outcomes import score, wilson  # noqa: E402


def test_unknown_is_not_counted_as_right_or_wrong():
    s = score({"a": "send", "b": "fall", "c": "fall", "d": "not_shown", "e": "send"},
              {"a": "send", "b": "unknown", "c": "send", "d": "unknown"})
    assert (s["ended"], s["answered"], s["right"]) == (3, 2, 1)
    assert (s["hidden"], s["hidden_right"], s["missing"]) == (1, 1, ["e"])


def test_perfect_score_on_few_clips_is_still_uncertain():
    lo, hi = wilson(3, 3)
    assert lo < 0.5 and hi == 1.0
