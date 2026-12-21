"""Synthetic checks for the COM-over-base heuristic. Run: python -m pytest tests/"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pose_extraction import FrameData  # noqa: E402
from src.features import detect_com_over_base_violations  # noqa: E402

FPS = 30.0


def pose(com_shift=0.0, foot_vis=0.9):
    """Upright climber; feet at x 0.45-0.55, torso shifted by com_shift."""
    t = 0.5 + com_shift
    return {
        "LEFT_SHOULDER": (t - 0.05, 0.30, 0, 0.9), "RIGHT_SHOULDER": (t + 0.05, 0.30, 0, 0.9),
        "LEFT_HIP": (t - 0.04, 0.50, 0, 0.9), "RIGHT_HIP": (t + 0.04, 0.50, 0, 0.9),
        "LEFT_ANKLE": (0.45, 0.80, 0, foot_vis), "RIGHT_ANKLE": (0.55, 0.80, 0, foot_vis),
        "LEFT_FOOT_INDEX": (0.44, 0.82, 0, foot_vis), "RIGHT_FOOT_INDEX": (0.56, 0.82, 0, foot_vis),
    }


def clip(segments):
    frames, i = [], 0
    for n, kw in segments:
        for _ in range(n):
            frames.append(FrameData(i, i / FPS, pose(**kw)))
            i += 1
    return frames


def test_sustained_lean_is_flagged():
    frames = clip([(30, {}), (30, {"com_shift": 0.2}), (30, {})])  # 1 s lean
    assert len(detect_com_over_base_violations(frames)) == 1


def test_brief_lean_is_ignored():
    frames = clip([(30, {}), (6, {"com_shift": 0.2}), (30, {})])  # 0.2 s
    assert detect_com_over_base_violations(frames) == []


def test_lean_with_hidden_feet_is_ignored():
    frames = clip([(30, {}), (30, {"com_shift": 0.2, "foot_vis": 0.3}), (30, {})])
    assert detect_com_over_base_violations(frames) == []


def test_balanced_clip_has_no_flags():
    assert detect_com_over_base_violations(clip([(90, {})])) == []


def test_old_behaviour_still_available():
    frames = clip([(30, {}), (6, {"com_shift": 0.2, "foot_vis": 0.3}), (30, {})])
    flags = detect_com_over_base_violations(frames, min_duration_s=0, min_foot_vis=0)
    assert len(flags) == 1
