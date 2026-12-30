"""
people.py

Picks the climber when several people are in the shot. The pose model
returns up to a few skeletons per frame in no fixed order; this links them
into one track per person and keeps the track that climbs.
"""

import numpy as np

TORSO = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")

MAX_STEP = 0.6          # body-lengths a person can move between two frames...
MAX_SPEED = 12.0        # ...plus this many per second of missed detections
MAX_GAP_S = 0.5         # a track ends after this long without a match
JOIN_GAP_S = 3.0        # tracks this close in time can be the same climber
JOIN_DISTANCE = 1.5     # body-lengths apart where one track ends and the next starts
SCALE_RATIO = 1.8       # torso length can't change more than this within a person


class _Track:
    def __init__(self, frame, pose, centre, scale):
        self.frames, self.poses = [frame], [pose]
        self.centres, self.scales = [centre], [scale]

    def add(self, frame, pose, centre, scale):
        self.frames.append(frame)
        self.poses.append(pose)
        self.centres.append(centre)
        self.scales.append(scale)

    @property
    def scale(self):
        return float(np.median(self.scales[-15:]))

    def climbing_score(self):
        """Vertical travel in body-lengths, with outliers trimmed."""
        y = np.array([c[1] for c in self.centres])
        return float(np.percentile(y, 95) - np.percentile(y, 5)) / float(np.median(self.scales))


def _centre_and_scale(pose, aspect):
    pts = np.array([[pose[k][0] * aspect, pose[k][1]] for k in TORSO])
    shoulders, hips = pts[:2].mean(axis=0), pts[2:].mean(axis=0)
    return (shoulders + hips) / 2, max(float(np.linalg.norm(shoulders - hips)), 1e-3)


def _same_size(a, b):
    return max(a, b) / min(a, b) <= SCALE_RATIO


def link_tracks(candidates: list[list[dict]], fps: float, aspect: float) -> list[_Track]:
    """Links each frame's skeletons to the nearest open track, closest pairs first."""
    tracks: list[_Track] = []
    for i, poses in enumerate(candidates):
        people = [(p, *_centre_and_scale(p, aspect)) for p in poses]
        open_tracks = [t for t in tracks if (i - t.frames[-1]) / fps <= MAX_GAP_S]
        pairs = []
        for ti, t in enumerate(open_tracks):
            missed_s = (i - t.frames[-1] - 1) / fps
            for pi, (_, c, s) in enumerate(people):
                d = np.linalg.norm(c - t.centres[-1]) / t.scale
                if d <= MAX_STEP + MAX_SPEED * missed_s and _same_size(s, t.scale):
                    pairs.append((d, ti, pi))
        used_t, used_p = set(), set()
        for _, ti, pi in sorted(pairs):
            if ti not in used_t and pi not in used_p:
                used_t.add(ti)
                used_p.add(pi)
                open_tracks[ti].add(i, *people[pi])
        tracks += [_Track(i, *person) for pi, person in enumerate(people) if pi not in used_p]
    return tracks


def follow_climber(candidates: list[list[dict]], fps: float, aspect: float) -> list[dict | None]:
    """
    One pose (or None) per frame: the person who moves up and down the most,
    plus shorter tracks that pick up where that one was lost.
    """
    tracks = link_tracks(candidates, fps, aspect)
    out: list[dict | None] = [None] * len(candidates)
    long_enough = [t for t in tracks if len(t.frames) >= fps] or tracks
    if not long_enough:
        return out

    chain = [max(long_enough, key=lambda t: (t.climbing_score(), len(t.frames)))]
    rest = [t for t in tracks if t is not chain[0]]
    while True:
        best = None
        for t in rest:
            for gap, d in (_join(chain[-1], t, fps), _join(t, chain[0], fps)):
                if gap is not None and (best is None or (gap, d) < best[:2]):
                    best = (gap, d, t)
        if best is None:
            break
        t = best[2]
        rest.remove(t)
        chain.insert(0, t) if t.frames[-1] < chain[0].frames[0] else chain.append(t)

    for t in chain:
        for i, pose in zip(t.frames, t.poses):
            out[i] = pose
    return out


def _join(first: _Track, second: _Track, fps: float):
    """(gap in seconds, distance) if `second` can continue `first`, else (None, None)."""
    gap = (second.frames[0] - first.frames[-1]) / fps
    d = float(np.linalg.norm(second.centres[0] - first.centres[-1])) / first.scale
    if 0 < gap <= JOIN_GAP_S and d <= JOIN_DISTANCE and _same_size(first.scale, second.scale):
        return gap, d
    return None, None
