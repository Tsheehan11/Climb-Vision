"""Synthetic checks for climb type. Run: python -m pytest tests/"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.climb_type import classify_climb  # noqa: E402
from src.pose_extraction import FrameData  # noqa: E402

FPS = 30.0
TORSO = 0.15  # shoulder-to-hip distance in the synthetic poses
WIDE = 16 / 9


def pose(wall_deg=0.0, body_side=1, offset=0.8, rise=0.0, aspect=WIDE, vis=0.9, hands_up=True,
         across=0.0):
    """Side-on climber. wall_deg > 0 overhangs; body_side is where the open air is."""
    lean = math.radians(wall_deg) * body_side

    def at(along, out):  # along the wall from the feet, and out from it, in torsos
        x = along * math.sin(lean) + out * body_side * math.cos(lean)
        y = along * math.cos(lean) - out * body_side * math.sin(lean)
        return (0.5 + (x + across) * TORSO / aspect, 0.85 - (y + rise) * TORSO, 0, vis)

    points = {"WRIST": at(3.2 if hands_up else 1.2, 0), "ANKLE": at(0, 0),
              "FOOT_INDEX": at(0, 0), "SHOULDER": at(2.3, offset), "HIP": at(1.3, offset)}
    return {f"{side}_{part}": p for part, p in points.items() for side in ("LEFT", "RIGHT")}


def clip(seconds=3.0, rise=lambda t: 0.0, across=lambda t: 0.0, **kw):
    return [FrameData(i, i / FPS, pose(rise=rise(i / FPS), across=across(i / FPS), **kw))
            for i in range(int(seconds * FPS))]


@pytest.mark.parametrize("body_side", [1, -1])
@pytest.mark.parametrize("deg,label", [(30, "overhang"), (0, "vertical"), (-20, "slab")])
def test_wall_angle_from_either_side(deg, label, body_side):
    result = classify_climb(clip(wall_deg=deg, body_side=body_side), WIDE)
    assert result.wall_angle == label
    assert result.wall_angle_deg == pytest.approx(deg, abs=1)


def test_angle_is_right_in_portrait_video():
    result = classify_climb(clip(wall_deg=30, aspect=9 / 16), 9 / 16)
    assert result.wall_angle_deg == pytest.approx(30, abs=1)


def test_no_wall_angle_when_filmed_from_behind():
    assert classify_climb(clip(offset=0.0), WIDE).wall_angle == "unknown"


def test_no_wall_angle_when_limbs_are_hidden():
    assert classify_climb(clip(wall_deg=30, vis=0.2), WIDE).wall_angle == "unknown"


def test_no_wall_angle_for_someone_standing_with_hands_down():
    assert classify_climb(clip(hands_up=False), WIDE).wall_angle == "unknown"


def test_slow_climbing_is_static():
    result = classify_climb(clip(rise=lambda t: 0.5 * t), WIDE)
    assert (result.movement, result.dynamic_moves_s) == ("static", [])


def jump(t, start=1.0, push=0.25, v0=5.0, gravity=19.6):
    """Push off for 0.25 s up to 5 body-lengths/s, then coast up to catch the
    hold at the top (gravity for a 0.5 m torso)."""
    t = max(t - start, 0)
    if t < push:
        return v0 / push * t * t / 2
    t = min(t - push, v0 / gravity)
    return v0 * push / 2 + v0 * t - gravity * t * t / 2


def test_one_leap_is_one_dynamic_move():
    result = classify_climb(clip(rise=jump), WIDE)
    assert result.movement == "dynamic"
    assert len(result.dynamic_moves_s) == 1
    assert result.dynamic_moves_s[0] == pytest.approx(1.0, abs=0.15)


def test_falling_is_not_a_dynamic_move():
    result = classify_climb(clip(rise=lambda t: -9.8 * max(0, t - 2.5) ** 2), WIDE)
    assert result.movement == "static"


def test_slow_motion_needs_playback_speed():
    slowed = clip(seconds=9, rise=lambda t: jump(t / 3))
    assert classify_climb(slowed, WIDE).movement == "static"
    assert classify_climb(slowed, WIDE, playback_speed=1 / 3).movement == "dynamic"


def test_no_climber_gives_no_answer():
    result = classify_climb([FrameData(i, i / FPS, {}, detected=False) for i in range(90)], WIDE)
    assert (result.wall_angle, result.movement) == ("unknown", "unknown")


def test_sideways_leap_from_behind_is_dynamic():
    result = classify_climb(clip(offset=0.0, across=lambda t: jump(t) - 0.5), WIDE)
    assert result.movement == "dynamic"


def test_walking_past_is_not_a_dynamic_move():
    path = dict(seconds=2.5, across=lambda t: 3 * t - 3.5)
    assert classify_climb(clip(hands_up=False, **path), WIDE).dynamic_moves_s == []
    assert classify_climb(clip(hands_up=True, **path), WIDE).dynamic_moves_s != []


def test_swinging_sideways_while_falling_is_not_a_dynamic_move():
    fall = clip(offset=0.0, rise=lambda t: -9.8 * max(0, t - 2.4) ** 2,
                across=lambda t: 1.0 * max(0, t - 2.4))
    assert classify_climb(fall, WIDE).movement == "static"


def test_entered_wall_angle_is_used():
    result = classify_climb(clip(offset=0.0), WIDE, wall="slab")
    assert (result.wall_angle, result.wall_angle_reason) == ("slab", "entered by hand")
