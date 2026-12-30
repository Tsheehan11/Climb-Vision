"""Following the climber when a spotter is in the shot."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.people import follow_climber  # noqa: E402
from test_features import FPS, pose  # noqa: E402


def shifted(dx, up):
    return {k: (x + dx, y, z, v) for k, (x, y, z, v) in pose(up=up).items()}


def scene(n=150, lost=()):
    """A climber going up at the left and a spotter standing still at the right,
    returned in random order. Frames in `lost` have no climber."""
    rng, climber, frames = random.Random(0), [], []
    for i in range(n):
        c, s = shifted(-0.2, 0.3 * i / n), shifted(0.2, 0.0)
        people = [s] if i in lost else [c, s]
        rng.shuffle(people)
        climber.append(None if i in lost else c)
        frames.append(people)
    return frames, climber


def test_follows_the_climber_not_the_spotter():
    frames, climber = scene()
    assert follow_climber(frames, FPS, 1.0) == climber


def test_picks_the_climber_up_again_and_never_swaps_to_the_spotter():
    frames, climber = scene(lost=range(60, 90))
    assert follow_climber(frames, FPS, 1.0) == climber


def test_climber_jumping_past_the_spotter_is_kept():
    frames, climber = [], []
    for i in range(120):
        up = 0.4 if i < 90 else max(0.0, 0.4 - 0.5 * 9 * ((i - 90) / FPS) ** 2 * 0.2)
        c, s = shifted(-0.05, up), shifted(0.15, 0.0)
        frames.append([s, c])
        climber.append(c)
    assert follow_climber(frames, FPS, 1.0) == climber


def test_empty_clip():
    assert follow_climber([[], [], []], FPS, 1.0) == [None, None, None]
