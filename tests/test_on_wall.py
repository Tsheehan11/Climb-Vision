"""On-wall labelling, with and without the mat in the clip."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis import analyze  # noqa: E402
from test_features import FPS, clip  # noqa: E402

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
