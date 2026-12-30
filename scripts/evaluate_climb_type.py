"""
Compare climb_type.py with hand labels.

    python scripts/evaluate_climb_type.py path/to/clips/

Reads analysis/climb_type_labels.csv, runs every labelled clip found in the
folder, writes analysis/climb_type_results.csv and prints the score. A clip
labelled "unsure" is run but not scored. "unknown" counts as no answer, not as
a wrong one.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from main import _aspect_ratio  # noqa: E402
from src.climb_type import UNKNOWN, classify_climb  # noqa: E402
from src.pose_extraction import extract_pose_sequence, smooth_sequence  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "analysis/climb_type_labels.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/climb_type_results.csv")
    parser.add_argument("--model", default="pose_landmarker.task")
    args = parser.parse_args()

    rows = []
    for label in csv.DictReader(args.labels.open()):
        video = args.clips / f"{label['clip']}.mp4"
        if not video.exists():
            print(f"skipped {label['clip']}: not in {args.clips}")
            continue
        frames = smooth_sequence(extract_pose_sequence(str(video), model_path=args.model))
        result = classify_climb(frames, _aspect_ratio(str(video)))
        rows.append({
            "clip": label["clip"], "view": label["view"],
            "wall_label": label["wall_angle"], "wall_result": result.wall_angle,
            "wall_deg": result.wall_angle_deg, "wall_reason": result.wall_angle_reason,
            "movement_label": label["movement"], "movement_result": result.movement,
            "peak_upward_speed": result.peak_upward_speed,
            "dynamic_moves_s": " ".join(map(str, result.dynamic_moves_s)),
        })
        print(f"{label['clip']}: wall {result.wall_angle}, movement {result.movement}", flush=True)
    if not rows:
        sys.exit("No labelled clips found.")

    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    for kind in ("wall", "movement"):
        for name in sorted({r[f"{kind}_label"] for r in rows} - {"unsure"}):
            got = [r[f"{kind}_result"] for r in rows if r[f"{kind}_label"] == name]
            right, none = got.count(name), got.count(UNKNOWN)
            print(f"{kind} {name}: {right} right, {len(got) - right - none} wrong, "
                  f"{none} no answer, of {len(got)}")


if __name__ == "__main__":
    main()
