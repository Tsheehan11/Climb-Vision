"""Synthetic checks for send / fall / gave_up / unknown. Run: python -m pytest tests/"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import analyze  # noqa: E402
from src.pose_extraction import FrameData  # noqa: E402

FPS = 30.0
SCALE = 0.1          # shoulder-to-hip length in the frame
FLOOR_HIP_Y = 0.75   # hip height when standing on the mat
TOP_HIP_Y = 0.35


def pose(hip_y, x=0.5, hands="apart", tilt=0.0, wrist_vis=0.9):
    """hands: 'apart' (one high, one low), or 'matched' overhead."""
    sx, sy = x + tilt * SCALE, hip_y - SCALE * (1 - abs(tilt))
    left = (x - 0.01, sy - 0.12)
    right = (x + 0.01, sy - 0.12) if hands == "matched" else (x + 0.10, sy + 0.02)
    lm = {
        "LEFT_SHOULDER": (sx - .03, sy), "RIGHT_SHOULDER": (sx + .03, sy),
        "LEFT_ELBOW": (x - .04, sy - .05), "RIGHT_ELBOW": (x + .04, sy - .05),
        "LEFT_HIP": (x - .02, hip_y), "RIGHT_HIP": (x + .02, hip_y),
        "LEFT_KNEE": (x - .03, hip_y + .08), "RIGHT_KNEE": (x + .03, hip_y + .08),
        "LEFT_ANKLE": (x - .04, hip_y + .16), "RIGHT_ANKLE": (x + .04, hip_y + .16),
        "LEFT_FOOT_INDEX": (x - .05, hip_y + .17), "RIGHT_FOOT_INDEX": (x + .05, hip_y + .17),
    }
    out = {n: (*p, 0.0, 0.9) for n, p in lm.items()}
    out["LEFT_WRIST"] = (*left, 0.0, wrist_vis)
    out["RIGHT_WRIST"] = (*right, 0.0, wrist_vis)
    return out


def clip(*segments):
    """Each segment: (seconds, start_hip_y, end_hip_y, pose kwargs). `accelerate` = free fall."""
    frames = []
    for seconds, y0, y1, kw in segments:
        kw = dict(kw)
        dx, x0, accelerate = kw.pop("dx", 0.0), kw.pop("x0", 0.5), kw.pop("accelerate", False)
        n = int(seconds * FPS)
        for j in range(n):
            u = (j + 1) / n
            y = y0 + (y1 - y0) * (u * u if accelerate else u)
            i = len(frames)
            frames.append(FrameData(i, i / FPS, pose(y, x=x0 + dx * u, **kw)))
    return frames


STAND = (1.5, FLOOR_HIP_Y, FLOOR_HIP_Y, {})
CLIMB = (4.0, FLOOR_HIP_Y, TOP_HIP_Y, {})
HOLD_APART = (2.0, TOP_HIP_Y, TOP_HIP_Y, {})
MATCH = (2.0, TOP_HIP_Y, TOP_HIP_Y, {"hands": "matched"})
JUMP = (0.65, TOP_HIP_Y, FLOOR_HIP_Y, {"accelerate": True})          # 4 body-lengths under gravity
THROWN = (0.65, TOP_HIP_Y, FLOOR_HIP_Y, {"accelerate": True, "dx": 0.25})
DOWNCLIMB = (4.0, TOP_HIP_Y, FLOOR_HIP_Y, {})
LAND = (1.5, FLOOR_HIP_Y, FLOOR_HIP_Y, {})
LAND_ASIDE = (1.5, FLOOR_HIP_Y, FLOOR_HIP_Y, {"x0": 0.75})

FINISH = (0.5, TOP_HIP_Y - SCALE - 0.12)     # where the matched hands are


def outcome(*segments, finish=None, aspect=1.0):
    return analyze(clip(*segments), FPS, aspect, finish).outcome


def test_thrown_off_sideways_is_a_fall():
    assert outcome(STAND, CLIMB, HOLD_APART, THROWN, LAND_ASIDE).result == "fall"


def test_marked_finish_held_is_a_send():
    o = outcome(STAND, CLIMB, MATCH, JUMP, LAND, finish=FINISH)
    assert (o.result, o.confidence) == ("send", "high")


@pytest.mark.parametrize("aspect", [9 / 16, 16 / 9])
def test_marked_finish_works_for_portrait_and_landscape(aspect):
    assert outcome(STAND, CLIMB, MATCH, JUMP, LAND, finish=FINISH, aspect=aspect).result == "send"


def test_send_counts_even_if_the_way_down_is_messy():
    assert outcome(STAND, CLIMB, MATCH, THROWN, LAND_ASIDE, finish=FINISH).result == "send"


def test_jump_off_without_reaching_the_marked_finish_is_gave_up():
    assert outcome(STAND, CLIMB, HOLD_APART, JUMP, LAND, finish=FINISH).result == "gave_up"


def test_touching_the_finish_briefly_is_not_a_send():
    tap = (0.4, TOP_HIP_Y, TOP_HIP_Y, {"hands": "matched"})
    assert outcome(STAND, CLIMB, HOLD_APART, tap, JUMP, LAND, finish=FINISH).result == "gave_up"


@pytest.mark.parametrize("way_down", [JUMP, DOWNCLIMB])
def test_unmarked_finish_gives_only_a_low_confidence_send(way_down):
    o = outcome(STAND, CLIMB, MATCH, way_down, LAND)
    assert (o.result, o.confidence) == ("send", "low")


def test_unmarked_and_unmatched_is_unknown_not_a_send():
    assert outcome(STAND, CLIMB, HOLD_APART, JUMP, LAND).result == "unknown"


def test_clip_that_stops_on_the_wall_is_unknown():
    assert outcome(STAND, CLIMB, MATCH).result == "unknown"


def test_matched_start_hold_is_not_a_send():
    start = (2.0, FLOOR_HIP_Y - 0.05, FLOOR_HIP_Y - 0.05, {"hands": "matched"})
    assert outcome(STAND, start, LAND).result == "unknown"


def test_hidden_wrists_are_not_trusted():
    hidden = (2.0, TOP_HIP_Y, TOP_HIP_Y, {"hands": "matched", "wrist_vis": 0.2})
    assert outcome(STAND, CLIMB, hidden, JUMP, LAND, finish=FINISH).result != "send"


def test_tracker_jumping_to_someone_on_the_ground_is_not_a_drop():
    jump = (0.1, TOP_HIP_Y, FLOOR_HIP_Y, {})      # 4 body-lengths in 0.1 s: faster than gravity
    o = outcome(STAND, CLIMB, HOLD_APART, jump, LAND)
    assert o.result != "fall"
    assert any("tracking jump" in r for r in o.reasons)


def test_any_drop_short_of_the_marked_finish_is_a_failed_attempt():
    # from behind, a straight-down fall can't be told from a jump-off; success must not depend on it
    for way_down, land in ((JUMP, LAND), (THROWN, LAND_ASIDE)):
        assert outcome(STAND, CLIMB, HOLD_APART, way_down, land, finish=FINISH).success is False


def test_success_is_none_when_the_ending_is_not_shown():
    assert outcome(STAND, CLIMB, MATCH).success is None
