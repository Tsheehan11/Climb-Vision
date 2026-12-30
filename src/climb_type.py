"""
climb_type.py

First, rule-based guess at what type of climb a clip shows. Two separate labels:

- wall angle: slab, vertical or overhang
- movement:   static or dynamic

The usual camera is behind the climber. From there a clip does not show how
steep the wall is, so enter it (`--wall` in main.py) or the label is "unknown".
The pose model's depth estimate does not help: on stock clips filmed from
behind it put a vertical wall at 45 degrees and an overhanging one at 32.

How the wall angle is worked out if the clip happens to be side-on. Hands and feet are on the
wall, so the line from the feet to the hands runs roughly along it. The body
hangs on the open side of that line. If the line tips towards the body as it
goes up, the wall is overhanging; if it tips away, it is a slab.

How movement works. Speeds are in body-lengths (shoulder to hip, very roughly
0.5 m) per second. Controlled climbing moves the centre of mass (COM) at about
1 body-length/s or less. Leaving the wall upwards by even 15 cm takes about
1.7 m/s, or 3.4 body-lengths/s, so a clear burst up or sideways with a hand up on the wall is a dynamic move.
Downward bursts are falls or drops and do not count.
Slow-motion footage breaks this unless its `playback_speed` is given.

The thresholds come from that reasoning, not from fitting to clips. See
analysis/climb_type_results.csv for how they do on real footage.
"""

import math
from dataclasses import asdict, dataclass
from statistics import median

from src.features import _body_scale, _fps, _midpoint, estimate_center_of_mass
from src.pose_extraction import FrameData

UNKNOWN = "unknown"
WALL_ANGLES = ("slab", "vertical", "overhang")

# Wall angle, in degrees from vertical (positive = overhanging)
OVERHANG_MIN_DEG = 10.0
SLAB_MAX_DEG = -10.0
MIN_LIMB_VISIBILITY = 0.5
MIN_HANDS_ABOVE_FEET = 1.0    # body-lengths; less and the line's angle is noise
MIN_BODY_OFFSET = 0.25        # body-lengths the COM sits off the hands-feet line
MIN_SIDE_AGREEMENT = 0.8      # share of frames with the body on the same side
MIN_LABEL_AGREEMENT = 0.6     # share of frames that individually give the same label
FOOT_STILL_SPEED = 0.5        # body-lengths/s; faster means the foot is not on a hold
MIN_WALL_SECONDS = 1.0

# Movement
DYNAMIC_SPEED = 2.5           # COM speed up and/or sideways, body-lengths/s
MAX_SINKING_SPEED = 1.0       # moving down faster than this is a drop, not a move
MIN_BURST_S = 0.12
SPEED_WINDOW_S = 0.2
MAX_SCALE_CHANGE = 0.25       # bigger jumps in body size are tracking errors
MIN_MOVEMENT_SECONDS = 2.0


@dataclass
class ClimbType:
    wall_angle: str
    wall_angle_deg: float | None
    wall_angle_reason: str
    movement: str
    peak_move_speed: float | None
    dynamic_moves_s: list
    movement_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _in_frame(p) -> bool:
    return 0 <= p[0] <= 1 and 0 <= p[1] <= 1


def _visible(landmarks: dict, part: str) -> dict:
    """The left/right landmarks of a part that are in frame and clearly seen.
    Side-on, the far limb is often hidden, so one of the two is enough."""
    found = {side: landmarks.get(f"{side}_{part}") for side in ("LEFT", "RIGHT")}
    return {side: p for side, p in found.items()
            if p and p[3] >= MIN_LIMB_VISIBILITY and _in_frame(p)}


def _square(landmarks: dict, aspect: float) -> dict:
    """Landmarks are 0-1 in both directions; stretch x so angles are true."""
    return {n: (p[0] * aspect, *p[1:]) for n, p in landmarks.items()}


def _still_feet(before: FrameData, now: FrameData, after: FrameData, aspect: float, scale: float):
    """Visible ankles that are hardly moving, so likely on a hold and not dangling."""
    dt = after.timestamp_s - before.timestamp_s
    still = []
    for side, p in _visible(now.landmarks, "ANKLE").items():
        a, b = (f.landmarks.get(f"{side}_ANKLE") for f in (before, after))
        if a and b and dt > 0:
            moved = math.hypot((b[0] - a[0]) * aspect, b[1] - a[1])
            if moved / scale / dt <= FOOT_STILL_SPEED:
                still.append((p[0] * aspect, p[1]))
    return still


def _frame_lean(before: FrameData, now: FrameData, after: FrameData, aspect: float):
    """(signed lean of the feet-to-hand line in degrees, body offset from it in
    body-lengths), both positive towards the right of the image, or None."""
    square = _square(now.landmarks, aspect)
    com, scale = estimate_center_of_mass(square), _body_scale(square, 1.0)
    hands = _visible(now.landmarks, "WRIST").values()
    if not hands or com is None or not scale:
        return None
    feet = _still_feet(before, now, after, aspect, scale)
    if not feet:
        return None
    # The higher hand is the one holding on; the other may be hanging or resting.
    # Someone standing on the mat has both hands below their shoulders.
    if not _hand_up(now.landmarks):
        return None
    hand = min(hands, key=lambda p: p[1])
    hand = (hand[0] * aspect, hand[1])
    foot = _midpoint(feet[0], feet[-1])
    dx, up = hand[0] - foot[0], foot[1] - hand[1]
    if up < MIN_HANDS_ABOVE_FEET * scale:
        return None
    line_x = foot[0] + dx * (foot[1] - com[1]) / up
    lean = math.atan2(dx, up)
    return math.degrees(lean), (com[0] - line_x) * math.cos(lean) / scale


def _hand_up(landmarks: dict) -> bool:
    """A clearly seen hand is above the shoulders, as when holding on."""
    shoulders = [landmarks.get(f"{side}_SHOULDER") for side in ("LEFT", "RIGHT")]
    if None in shoulders:
        return False
    return any(p[1] < _midpoint(*shoulders)[1] for p in _visible(landmarks, "WRIST").values())


def _angle_label(degrees: float) -> str:
    if degrees >= OVERHANG_MIN_DEG:
        return "overhang"
    return "slab" if degrees <= SLAB_MAX_DEG else "vertical"


def classify_wall_angle(frames: list[FrameData], aspect: float) -> tuple[str, float | None, str]:
    """(label, degrees from vertical, reason). `aspect` is frame width / height."""
    half = max(1, round(SPEED_WINDOW_S * _fps(frames) / 2))
    leans = []
    for i in range(half, len(frames) - half):
        trio = frames[i - half], frames[i], frames[i + half]
        if all(f.detected for f in trio) and (lean := _frame_lean(*trio, aspect)):
            leans.append(lean)
    if len(leans) < MIN_WALL_SECONDS * _fps(frames):
        return UNKNOWN, None, "a hand and a planted foot not visible together for long enough"
    offset = median(o for _, o in leans)
    side = 1 if offset > 0 else -1
    agreement = sum(o * side > 0 for _, o in leans) / len(leans)
    if abs(offset) < MIN_BODY_OFFSET or agreement < MIN_SIDE_AGREEMENT:
        return UNKNOWN, None, "not side-on enough to see the wall's angle"
    angle = round(side * median(a for a, _ in leans), 1)
    label = _angle_label(angle)
    if sum(_angle_label(side * a) == label for a, _ in leans) < MIN_LABEL_AGREEMENT * len(leans):
        return UNKNOWN, None, "frames disagree about the wall's angle"
    return label, angle, f"feet-to-hand line over {len(leans)} frames"


def _move_speeds(frames: list[FrameData], aspect: float, playback_speed: float):
    """(timestamp, COM speed up and/or sideways in body-lengths/s) wherever it can
    be trusted and a hand is up on the wall. Dropping counts as 0."""
    step = max(1, round(SPEED_WINDOW_S * _fps(frames) / playback_speed / 2))
    body = []
    for f in frames:
        square = _square(f.landmarks, aspect) if f.detected else {}
        com = estimate_center_of_mass(square)
        if com and not _in_frame((com[0] / aspect, com[1])):
            com = None  # climber has left the picture; the pose is a guess
        body.append((com, _body_scale(square, 1.0)))
    out = []
    for i in range(step, len(frames) - step):
        (c0, s0), (c1, s1) = body[i - step], body[i + step]
        window = body[i - step:i + step + 1]
        if not any(_hand_up(f.landmarks) for f in frames[i - step:i + step + 1]):
            continue  # walking past the camera is also fast and sideways
        if any(c is None or not s for c, s in window):
            continue
        if abs(s1 - s0) > MAX_SCALE_CHANGE * max(s0, s1):
            continue
        dt = (frames[i + step].timestamp_s - frames[i - step].timestamp_s) * playback_speed
        scale = median(s for _, s in window)
        up, across = (c0[1] - c1[1]) / scale / dt, (c1[0] - c0[0]) / scale / dt
        speed = 0.0 if up < -MAX_SINKING_SPEED else math.hypot(max(up, 0.0), across)
        out.append((frames[i].timestamp_s, speed))
    return out


def classify_movement(frames: list[FrameData], aspect: float, playback_speed: float = 1.0):
    """(label, peak speed, start times of dynamic moves, reason).

    `playback_speed` is how fast the clip plays against real life: 0.5 for
    footage slowed down to half speed. Assumes a static camera.
    """
    fps = _fps(frames)
    speeds = _move_speeds(frames, aspect, playback_speed)
    if len(speeds) < MIN_MOVEMENT_SECONDS * fps:
        return UNKNOWN, None, [], "body not tracked for long enough"
    need = max(2, round(MIN_BURST_S / playback_speed * fps))
    moves, run = [], []
    for t, v in speeds + [(math.inf, 0.0)]:
        if v >= DYNAMIC_SPEED and (not run or t - run[-1] < 1.5 / fps):
            run.append(t)
            continue
        if len(run) >= need:
            moves.append(round(run[0], 2))
        run = [t] if v >= DYNAMIC_SPEED else []
    peak = round(max(v for _, v in speeds), 2)
    label = "dynamic" if moves else "static"
    return label, peak, moves, f"{len(moves)} fast move(s) up or sideways"


def classify_climb(frames: list[FrameData], aspect: float, playback_speed: float = 1.0,
                   wall: str | None = None) -> ClimbType:
    """Classify a smoothed pose sequence. `aspect` is frame width / height, `wall`
    the wall angle if the person has given it."""
    angle = (wall, None, "entered by hand") if wall else classify_wall_angle(frames, aspect)
    return ClimbType(*angle, *classify_movement(frames, aspect, playback_speed))
