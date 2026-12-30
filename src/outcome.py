"""
outcome.py

Decides how an attempt ended: send, fall, gave_up, or unknown.

falls.py answers "did the climber drop, and did it look controlled?". That is
not the same question: a controlled jump-off happens after a send and also
after giving up halfway. What separates them is whether the climber controlled
the finish hold, so that is what this module looks for.

Two ways of finding the finish:

    marked     The caller passes the finish hold's position (main.py --finish).
               Both hands on it for FINISH_HOLD_S is a send, the usual
               bouldering rule. This is the reliable mode. It needs a static
               camera, because the position is fixed in the image.
    inferred   Nobody marked it. Both hands together at the highest point the
               hands reached is taken as a *likely* send. It can't tell the
               finish from any other hold matched at the high point of a failed
               attempt, so it never reports more than low confidence.

Fall and gave_up can be mixed up. The usual camera is behind the climber, where a
fall straight down or back towards the camera has no sideways motion to give it
away. `success` doesn't depend on that call: with the finish marked, both are a
failed attempt.

`unknown` is a real answer. Most clips stop before the climb does, and calling
those sends because no fall was seen would inflate every success rate built on
top of this.

Distances are in body-scales (shoulder-to-hip length).
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from src.falls import Drop
from src.kinematics import Kinematics, clean_runs, runs_of
from src.pose_extraction import FrameData

SEND, FALL, GAVE_UP, UNKNOWN = "send", "fall", "gave_up", "unknown"

# --- is a detected drop physically possible? --------------------------------
GRAVITY = 20.0              # 9.8 m/s^2 with a ~0.5 m shoulder-to-hip length
SPEED_SLACK = 1.5           # allowance for scale error and keypoint jitter

# --- control of the finish --------------------------------------------------
FINISH_RADIUS = 0.6         # wrist this close to the marked finish = on it
MATCH_RADIUS = 0.8          # wrists this close together = both on one hold
HIGH_BAND = 0.5             # ...and this close to the highest point reached
FINISH_HOLD_S = 1.0
MAX_HOLD_GAP_S = 0.2
MIN_WRIST_VISIBILITY = 0.5
MIN_CLIMB_HEIGHT = 1.0      # COM must have risen this far, or it's a start hold

# --- coming down without a drop ---------------------------------------------
MIN_DOWNCLIMB = 1.5         # COM ends this far below its highest point


@dataclass
class Outcome:
    result: str                      # "send" | "fall" | "gave_up" | "unknown"
    confidence: str                  # "high" | "medium" | "low" | "none"
    at_s: float | None = None        # when it was decided: finish held, or release
    reasons: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool | None:
        """Did they do the climb? None when the clip can't answer that."""
        return None if self.result == UNKNOWN else self.result == SEND

    def to_report(self) -> dict:
        return {"success": self.success, **asdict(self)}


def is_physical(d: Drop) -> bool:
    """
    A body can't fall faster than gravity allows: v = sqrt(2 g h). A "drop"
    well above that is the tracker jumping to another person or onto a hold.
    """
    return d.peak_speed <= SPEED_SLACK * (2 * GRAVITY * d.height) ** 0.5


def _held(mask: np.ndarray, fps: float) -> tuple[int, int] | None:
    """First run of `mask` lasting FINISH_HOLD_S, ignoring brief dropouts."""
    need = max(1, int(round(FINISH_HOLD_S * fps)))
    runs = runs_of(clean_runs(mask, need, int(MAX_HOLD_GAP_S * fps)))
    return next(((s, e) for s, e in runs if e - s + 1 >= need), None)


def _wrists_visible(raw: list[FrameData]) -> np.ndarray:
    return np.array([f.detected and all(
        w in f.landmarks and f.landmarks[w][3] >= MIN_WRIST_VISIBILITY
        for w in ("LEFT_WRIST", "RIGHT_WRIST")) for f in raw])


def _finish_control(k: Kinematics, usable: np.ndarray,
                    finish: tuple[float, float]) -> tuple[int, int] | None:
    target = np.array([finish[0] * k.aspect, finish[1]])      # to the units of k.wrists
    dist = np.linalg.norm(k.wrists - target, axis=2) / k.scale[:, None]
    return _held(usable & (np.nan_to_num(dist, nan=np.inf) <= FINISH_RADIUS).all(axis=1), k.fps)


def _matched_at_high_point(k: Kinematics, usable: np.ndarray) -> tuple[int, int] | None:
    if not usable.any():
        return None
    y = np.where(usable[:, None], k.wrists[:, :, 1], np.nan)
    top = np.nanpercentile(np.nanmin(y[usable], axis=1), 2)   # not min(): one bad frame
    apart = np.linalg.norm(k.wrists[:, 0] - k.wrists[:, 1], axis=1) / k.scale
    lower_hand = (np.max(k.wrists[:, :, 1], axis=1) - top) / k.scale
    com_y = np.where(k.present, k.com[:, 1], np.nan)
    lowest_so_far = np.fmax.accumulate(com_y)                 # image y grows downwards
    risen = (lowest_so_far - com_y) / k.scale
    with np.errstate(invalid="ignore"):
        mask = usable & (apart <= MATCH_RADIUS) & (lower_hand <= HIGH_BAND) & (risen >= MIN_CLIMB_HEIGHT)
    return _held(mask, k.fps)


def _climbed_down_s(k: Kinematics, end: int) -> float | None:
    """Time of the last tracked frame, if it is well below the high point."""
    idx = np.flatnonzero(k.present[:end])
    if len(idx) == 0:
        return None
    tail = idx[idx >= idx[-1] - int(0.5 * k.fps)]
    down = (np.median(k.com[tail, 1]) - np.min(k.com[idx, 1])) / np.median(k.scale[tail])
    return idx[-1] / k.fps if down >= MIN_DOWNCLIMB else None


def judge_outcome(k: Kinematics, drops: list[Drop], raw: list[FrameData],
                  finish: tuple[float, float] | None = None) -> Outcome:
    """
    Outcome of the last attempt in the clip. `finish` is the finish hold in
    fractions of frame width and height, if someone marked it.
    `drops` must already have been through falls.classify_drop().
    """
    real = [d for d in drops if is_physical(d)]
    drop = real[-1] if real else None
    ignored = [f"ignored a tracking jump at {d.release_s}s" for d in drops if not is_physical(d)]

    # only look at the last attempt: after the previous drop, before the final one
    start = real[-2].landing_frame + 1 if len(real) > 1 else 0
    end = drop.release_frame if drop else k.n
    usable = k.present & _wrists_visible(raw)
    usable[:start] = usable[end:] = False

    def out(result, confidence, at_s, *reasons):
        return Outcome(result, confidence, None if at_s is None else round(float(at_s), 2),
                       [*reasons, *ignored])

    if finish is not None:
        held = _finish_control(k, usable, finish)
        if held:
            return out(SEND, "high", held[0] / k.fps,
                       f"both hands on the marked finish for {(held[1] - held[0] + 1) / k.fps:.1f}s")

    if drop and drop.kind == "fall":
        # without a marked finish this could also be a send followed by a clumsy jump-off
        return out(FALL, "low" if finish is None else "medium", drop.release_s, *drop.reasons)

    came_down = drop.release_s if drop else _climbed_down_s(k, end)
    if came_down is None:
        return out(UNKNOWN, "none", None, "the clip doesn't show how the climb ended")
    how = "dropped with no visible loss of control" if drop else "climbed down"

    if finish is not None:
        return out(GAVE_UP, "medium", came_down, f"{how} without both hands on the marked finish")

    held = _matched_at_high_point(k, usable)
    if held:
        return out(SEND, "low", held[0] / k.fps,
                   f"both hands together at the highest point for {(held[1] - held[0] + 1) / k.fps:.1f}s, then {how}",
                   "finish hold not marked, so this could be a hold below it")
    return out(UNKNOWN, "none", came_down,
               f"{how}, but the finish hold isn't marked and no two-handed hold at the high point was seen")
