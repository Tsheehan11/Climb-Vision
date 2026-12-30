"""
compare_rules.py

Scores lean rules against the hand-reviewed spans in
analysis/pexels_lean_spans.csv, using saved keypoints (no video needed).

    found   share of the labelled lean time that gets flagged
    extra   flagged time outside any labelled lean (uncertain spans ignored)
    flags   number of flags raised

Usage: python scripts/compare_rules.py [--per-clip]
"""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis import analyze  # noqa: E402
from src.features import find_com_over_base_runs  # noqa: E402
from src.pose_extraction import FrameData, smooth_sequence  # noqa: E402

FOOT_POINTS = ("LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX")
LEAN, UNCERTAIN = {"correct", "missed"}, {"uncertain"}


def load_keypoints(path: Path):
    """(frames, fps, aspect) from a saved analysis/keypoints/*.json.gz file."""
    d = json.loads(gzip.decompress(path.read_bytes()))
    frames = [FrameData(f["i"], f["t"], {k: tuple(v) for k, v in f["lm"].items()}, f["d"])
              for f in d["frames"]]
    return frames, d["fps"], d["width"] / d["height"]


def load_spans(path: Path):
    spans = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            spans.setdefault(r["clip"], []).append(
                (r["verdict"], int(r["start_frame"]), int(r["end_frame"])))
    return spans


def rules():
    """name -> function(frames, fps, aspect) returning runs of (frame, severity)."""
    def rule(mask=None, **kw):
        def f(raw, fps, aspect):
            m = getattr(analyze(raw, fps, aspect).kin, mask) if mask else None
            return find_com_over_base_runs(smooth_sequence(raw), aspect,
                                           frame_mask=m, **kw)
        return f
    return {
        "previous (PR #2)": previous_rule,
        "current": rule("on_wall"),
        "current, any foot visibility": rule("on_wall", min_foot_vis=0),
        "current, 0.15 margin": rule("on_wall", margin_ratio=0.15),
        "current, no on-wall check": rule(),
    }


def previous_rule(raw, fps, aspect):
    """The rule from PR #2: all foot points >= 0.55 visible, 0.15 margin, no gaps
    allowed, and x and y mixed without correcting for the frame's shape."""
    frames = smooth_sequence(raw)
    for f in frames:
        vis = [f.landmarks[k][3] for k in FOOT_POINTS if k in f.landmarks]
        if vis and min(vis) < 0.55:
            f.landmarks = {}
    return find_com_over_base_runs(frames, 1.0, margin_ratio=0.15, max_gap_s=0, min_foot_vis=0)


def score(runs, spans, n):
    flagged, lean, skip = (np.zeros(n, bool) for _ in range(3))
    for run in runs:
        flagged[run[0][0].frame_idx:run[-1][0].frame_idx + 1] = True
    for verdict, a, b in spans:
        if verdict in LEAN:
            lean[a:b + 1] = True
        elif verdict in UNCERTAIN:
            skip[a:b + 1] = True
    return (flagged & lean).sum(), lean.sum(), (flagged & ~lean & ~skip).sum()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-clip", action="store_true")
    args = ap.parse_args()
    all_spans = load_spans(ROOT / "analysis" / "pexels_lean_spans.csv")
    print(f"{'model':6} {'rule':42} {'found':>12} {'extra':>7} {'flags':>6}")
    for model in ("lite", "full", "heavy"):
        for name, rule in rules().items():
            tot = np.zeros(4)
            for clip, spans in all_spans.items():
                raw, fps, aspect = load_keypoints(ROOT / "analysis" / "keypoints" / f"{clip}_{model}.json.gz")
                runs = rule(raw, fps, aspect)
                hit, lean, extra = (x / fps for x in score(runs, spans, len(raw)))
                tot += (hit, lean, extra, len(runs))
                if args.per_clip:
                    print(f"   {clip:20} {name:36} {hit:5.1f}/{lean:4.1f}s {extra:6.1f}s {len(runs):4}")
            hit, lean, extra, k = tot
            print(f"{model:6} {name:42} {hit:5.1f}/{lean:4.1f}s {extra:6.1f}s {int(k):6}")
