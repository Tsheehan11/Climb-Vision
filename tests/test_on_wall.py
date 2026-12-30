"""On-wall labelling, with and without the mat in the clip."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis import analyze  # noqa: E402
from test_features import FPS, clip, pose  # noqa: E402

CLIMBING = {"high_foot": 0.15}


def test_clip_that_starts_mid_wall_is_all_climbing():
    kin = analyze(clip([(120, CLIMBING)]), FPS, 1.0).kin
    assert not kin.mat_seen
    assert kin.on_wall.all()


def test_standing_on_the_mat_is_not_climbing():
    kin = analyze(clip([(60, {}), (60, {**CLIMBING, "up": 0.15})]), FPS, 1.0).kin
    assert kin.mat_seen
    assert not kin.on_wall[:55].any()
    assert kin.on_wall[65:].all()


def test_nobody_leaves_the_mat():
    assert not analyze(clip([(120, {})]), FPS, 1.0).kin.on_wall.any()


def test_lying_on_the_mat_with_feet_up_after_a_fall_is_not_climbing():
    def lying():
        lm = pose()
        for k, (x, y, z, v) in lm.items():  # back on the mat, legs in the air
            on_back = "SHOULDER" in k or "HIP" in k
            lm[k] = (x + (0.2 if "SHOULDER" in k else 0), 0.78 if on_back else 0.55, z, v)
        return lm

    frames = clip([(30, {}), (60, {**CLIMBING, "up": 0.25}), (90, {})])
    for i in range(90, 100):  # falls 0.25 in a third of a second
        frames[i].landmarks = pose(**CLIMBING, up=0.25 * (1 - (i - 89) / 10))
    for i in range(105, 180):
        frames[i].landmarks = lying()
    result = analyze(frames, FPS, 1.0)
    assert result.drops
    assert result.kin.on_wall[40:85].all()
    assert not result.kin.on_wall[100:].any()
