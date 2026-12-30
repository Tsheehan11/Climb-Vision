"""Synthetic checks for the COM-over-base heuristic. Run: python -m pytest tests/"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pose_extraction import FrameData  # noqa: E402
from src.features import detect_com_over_base_violations  # noqa: E402

FPS = 30.0


def pose(com_shift=0.0, foot_vis=0.9, high_foot=0.0, up=0.0):
    """Upright climber; feet at x 0.45-0.55, torso shifted by com_shift.
    high_foot raises the left foot (as on a hold), up raises the whole body."""
    t = 0.5 + com_shift
    lm = {
        "LEFT_SHOULDER": (t - 0.05, 0.30, 0, 0.9), "RIGHT_SHOULDER": (t + 0.05, 0.30, 0, 0.9),
        "LEFT_HIP": (t - 0.04, 0.50, 0, 0.9), "RIGHT_HIP": (t + 0.04, 0.50, 0, 0.9),
        "LEFT_ELBOW": (t - 0.08, 0.25, 0, 0.9), "RIGHT_ELBOW": (t + 0.08, 0.25, 0, 0.9),
        "LEFT_WRIST": (t - 0.08, 0.15, 0, 0.9), "RIGHT_WRIST": (t + 0.08, 0.15, 0, 0.9),
        "LEFT_KNEE": (0.46, 0.65, 0, 0.9), "RIGHT_KNEE": (0.54, 0.65, 0, 0.9),
        "LEFT_ANKLE": (0.45, 0.80 - high_foot, 0, foot_vis), "RIGHT_ANKLE": (0.55, 0.80, 0, foot_vis),
        "LEFT_FOOT_INDEX": (0.44, 0.82 - high_foot, 0, foot_vis),
        "RIGHT_FOOT_INDEX": (0.56, 0.82, 0, foot_vis),
    }
    return {n: (x, y - up, z, v) for n, (x, y, z, v) in lm.items()}


def clip(segments):
    frames, i = [], 0
    for n, kw in segments:
        for _ in range(n):
            frames.append(FrameData(i, i / FPS, pose(**kw)))
            i += 1
    return frames


def test_sustained_lean_is_flagged():
    frames = clip([(30, {}), (30, {"com_shift": 0.2}), (30, {})])  # 1 s lean
    assert len(detect_com_over_base_violations(frames, 1.0)) == 1


def test_brief_lean_is_ignored():
    frames = clip([(30, {}), (6, {"com_shift": 0.2}), (30, {})])  # 0.2 s
    assert detect_com_over_base_violations(frames, 1.0) == []


def test_lean_with_hidden_feet_is_ignored():
    frames = clip([(30, {}), (30, {"com_shift": 0.2, "foot_vis": 0.3}), (30, {})])
    assert detect_com_over_base_violations(frames, 1.0) == []


def test_balanced_clip_has_no_flags():
    assert detect_com_over_base_violations(clip([(90, {})]), 1.0) == []


def test_flicker_does_not_split_a_lean():
    lean = {"com_shift": 0.2}
    frames = clip([(30, lean), (4, {**lean, "foot_vis": 0.1}), (30, lean)])
    assert len(detect_com_over_base_violations(frames, 1.0)) == 1


def test_one_visible_foot_is_enough():
    frames = clip([(30, {}), (30, {"com_shift": 0.2}), (30, {})])
    for f in frames:  # the hidden far foot is guessed to be under the hips
        for part in ("ANKLE", "FOOT_INDEX"):
            f.landmarks[f"RIGHT_{part}"] = (f.landmarks["RIGHT_HIP"][0], 0.8, 0, 0.1)
    flags = detect_com_over_base_violations(frames, 1.0)
    assert any(30 <= f.frame_idx < 60 for f in flags)


def test_same_pose_gives_same_severity_in_any_frame_shape():
    def flags(aspect):
        frames = clip([(30, {}), (30, {"com_shift": 0.2}), (30, {})])
        for f in frames:  # the same body in the middle of a wider or narrower frame
            f.landmarks = {k: (0.5 + (x - 0.5) / aspect, y, z, v)
                           for k, (x, y, z, v) in f.landmarks.items()}
        return detect_com_over_base_violations(frames, aspect)
    portrait, landscape = flags(9 / 16), flags(16 / 9)
    assert len(portrait) == len(landscape) == 1
    assert abs(portrait[0].severity - landscape[0].severity) < 1e-6
