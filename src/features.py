"""
features.py

Turns raw pose keypoints into climbing-specific technique metrics.
All measurements are normalized by body scale (shoulder-to-hip distance)
so they stay meaningful across different climbers, distances from camera,
and (later) handheld footage with some zoom drift.

v1 heuristic implemented: center-of-mass-over-base-of-support violation.
This is the single most common beginner fault — climbing "away from the
wall" or reaching with the COM outside the polygon formed by the limbs
in contact with holds — and it's a strong precursor to falls.
"""

from dataclasses import dataclass
from src.pose_extraction import FrameData


@dataclass
class TechniqueFlag:
    frame_idx: int
    timestamp_s: float
    flag_type: str
    severity: float  # 0-1, how far outside the threshold
    message: str


def _midpoint(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _body_scale(landmarks: dict, aspect: float) -> float | None:
    """Shoulder-to-hip distance as a fraction of frame height, used to scale
    all other thresholds so they're consistent regardless of camera distance.
    `aspect` is frame width / height (see pose_extraction.video_info)."""
    try:
        ls = landmarks["LEFT_SHOULDER"]
        rs = landmarks["RIGHT_SHOULDER"]
        lh = landmarks["LEFT_HIP"]
        rh = landmarks["RIGHT_HIP"]
    except KeyError:
        return None
    shoulder_mid = _midpoint(ls, rs)
    hip_mid = _midpoint(lh, rh)
    dx = (shoulder_mid[0] - hip_mid[0]) * aspect
    dy = shoulder_mid[1] - hip_mid[1]
    return (dx ** 2 + dy ** 2) ** 0.5


def estimate_center_of_mass(landmarks: dict) -> tuple[float, float] | None:
    """
    Rough COM estimate: weighted average of hip midpoint (dominant mass)
    and shoulder midpoint. Good enough for flagging purposes — a full
    segmental COM model is a v2 upgrade, not needed to get useful signal.
    """
    try:
        lh, rh = landmarks["LEFT_HIP"], landmarks["RIGHT_HIP"]
        ls, rs = landmarks["LEFT_SHOULDER"], landmarks["RIGHT_SHOULDER"]
    except KeyError:
        return None
    hip_mid = _midpoint(lh, rh)
    shoulder_mid = _midpoint(ls, rs)
    # Hips carry roughly 60% of the COM weighting for a climber's typical
    # limb-splayed posture; this is a tunable approximation, not gospel.
    com_x = 0.6 * hip_mid[0] + 0.4 * shoulder_mid[0]
    com_y = 0.6 * hip_mid[1] + 0.4 * shoulder_mid[1]
    return (com_x, com_y)


def base_of_support_x_range(landmarks: dict, min_foot_vis: float = 0.0) -> tuple[float, float] | None:
    """
    Horizontal span of the feet we can trust (assumes they are on holds,
    which is true most of the time in bouldering).

    A foot counts if its ankle and toe both have at least `min_foot_vis`
    visibility. In side-on footage the far foot is often hidden and the pose
    model guesses where it is, so one well-seen foot is enough; None if
    neither can be trusted.
    """
    xs = []
    for side in ("LEFT", "RIGHT"):
        pts = [landmarks.get(f"{side}_{part}") for part in ("ANKLE", "FOOT_INDEX")]
        if all(p is not None and p[3] >= min_foot_vis for p in pts):
            xs += [p[0] for p in pts]
    if not xs:
        return None
    return (min(xs), max(xs))


def _fps(frames: list[FrameData]) -> float:
    for a, b in zip(frames, frames[1:]):
        dt = b.timestamp_s - a.timestamp_s
        if dt > 0:
            return 1.0 / dt
    return 30.0


def find_com_over_base_runs(
    frames: list[FrameData],
    aspect: float,
    margin_ratio: float = 0.3,
    min_duration_s: float = 0.5,
    max_gap_s: float = 0.3,
    min_foot_vis: float = 0.5,
    frame_mask=None,
) -> list[list[tuple[FrameData, float]]]:
    """
    Finds stretches where the estimated COM x-position is outside the
    base-of-support x-range by more than `margin_ratio` * body_scale, for at
    least `min_duration_s` seconds. Each run is a list of (frame, severity)
    for its violating frames; gaps up to `max_gap_s` don't split a run, so one
    long lean with a tracking flicker stays one flag.

    `frame_mask` (one bool per frame, e.g. Kinematics.on_wall) restricts the
    check to frames where a climber is actually on the wall. It is what keeps
    phantom skeletons and people walking around from being flagged, so pass it
    for any real footage.

    main.py and scripts/review_flags.py both use this, so the flags being
    reviewed are always the flags in the report.

    Defaults were chosen on the five clips in analysis/pexels_lean_spans.csv;
    scripts/compare_rules.py shows the numbers. They have not been checked on
    clips they weren't chosen on.
    """
    fps = _fps(frames)
    min_frames = max(3, round(min_duration_s * fps))
    max_gap = int(max_gap_s * fps)
    runs = []
    for f in frames:
        if frame_mask is not None and not frame_mask[f.frame_idx]:
            continue
        severity = _violation_severity(f, aspect, margin_ratio, min_foot_vis)
        if severity is None:
            continue
        if runs and f.frame_idx - runs[-1][-1][0].frame_idx - 1 <= max_gap:
            runs[-1].append((f, severity))
        else:
            runs.append([(f, severity)])
    return [r for r in runs if r[-1][0].frame_idx - r[0][0].frame_idx + 1 >= min_frames]


def _violation_severity(f: FrameData, aspect: float, margin_ratio: float,
                        min_foot_vis: float) -> float | None:
    """0-1 overshoot if this frame is a violation, None if it isn't or can't be judged."""
    if not f.detected:
        return None
    com = estimate_center_of_mass(f.landmarks)
    base = base_of_support_x_range(f.landmarks, min_foot_vis)
    scale = _body_scale(f.landmarks, aspect)
    if com is None or base is None or not scale:
        return None
    margin = margin_ratio * scale
    lo, hi = base[0] * aspect - margin, base[1] * aspect + margin
    com_x = com[0] * aspect
    if lo <= com_x <= hi:
        return None
    return min(1.0, min(abs(com_x - lo), abs(com_x - hi)) / (scale + 1e-6))


def detect_com_over_base_violations(frames: list[FrameData], aspect: float,
                                    **thresholds) -> list[TechniqueFlag]:
    """One flag per run from `find_com_over_base_runs` (same keyword
    thresholds), reported at the run's peak-severity frame."""
    flags = []
    for run in find_com_over_base_runs(frames, aspect, **thresholds):
        f, severity = max(run, key=lambda r: r[1])
        flags.append(TechniqueFlag(
            frame_idx=f.frame_idx,
            timestamp_s=f.timestamp_s,
            flag_type="com_over_base",
            severity=round(severity, 3),
            message="Center of mass drifted outside base of support "
                    "(reaching/leaning away from the wall)",
        ))
    return flags
