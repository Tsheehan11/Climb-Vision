"""scripts/review_flags.py must review exactly the flags main.py reports."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.review_flags import review_clip  # noqa: E402
from src.features import detect_com_over_base_violations  # noqa: E402
from src.pose_extraction import smooth_sequence  # noqa: E402
from test_features import FPS, clip  # noqa: E402


def test_review_matches_report(tmp_path):
    rest = {"high_foot": 0.15}  # one foot up on a hold: climbing, not standing on the mat
    lean = {**rest, "com_shift": 0.2}
    frames = clip([(30, rest), (30, lean), (30, rest),          # sustained: flagged
                   (6, lean), (30, rest),                       # brief: ignored
                   (30, {**lean, "foot_vis": 0.3}), (30, rest)])  # hidden feet: ignored

    video = tmp_path / "synthetic.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 240))
    for _ in frames:
        wr.write(np.zeros((240, 320, 3), np.uint8))
    wr.release()
    clip_dir = tmp_path / "out" / "synthetic"
    clip_dir.mkdir(parents=True)
    # cached keypoints, so no pose model is needed
    (clip_dir / "keypoints_unused_1.json").write_text(json.dumps(
        [{"i": f.frame_idx, "t": f.timestamp_s, "lm": f.landmarks, "d": f.detected} for f in frames]))

    review_clip(video, tmp_path / "out", "unused.task", 8, 4, 200)

    expected = detect_com_over_base_violations(smooth_sequence(frames), 320 / 240)
    with open(clip_dir / "flag_review" / "diagnostics.csv") as fh:
        reviewed = [(int(r["frame"]), float(r["severity"])) for r in csv.DictReader(fh)]
    assert len(expected) == 1
    assert reviewed == [(f.frame_idx, f.severity) for f in expected]
