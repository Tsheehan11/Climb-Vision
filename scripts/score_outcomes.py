"""
score_outcomes.py

Compares the outcome in each outputs/<clip>/report.json with a label someone
made by watching the clip, and prints what the numbers can and can't support.

Labels CSV needs columns `clip` and `outcome`, where outcome is
send | fall | gave_up | not_shown (the clip doesn't show how the climb ended) |
unclear (a person couldn't tell either; left out of the score). Extra columns
are ignored.

`unknown` is reported separately from wrong answers: declining to answer is a
different failure from answering wrongly. For a not_shown clip it is correct.

Usage:
    python scripts/score_outcomes.py analysis/outcome_labels.csv
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("send", "fall", "gave_up", "not_shown", "unclear")


def wilson(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; stays sensible for small n, unlike +/- 1 sd."""
    if n == 0:
        return 0.0, 1.0
    p = right / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def score(labels: dict[str, str], detected: dict[str, str]) -> dict:
    pairs = Counter((labels[c], detected[c]) for c in labels if c in detected)
    ended = {p: n for p, n in pairs.items() if p[0] != "not_shown"}
    answered = {p: n for p, n in ended.items() if p[1] != "unknown"}
    hidden = {p: n for p, n in pairs.items() if p[0] == "not_shown"}
    return {
        "pairs": pairs,
        "missing": sorted(set(labels) - set(detected)),
        "ended": sum(ended.values()),
        "answered": sum(answered.values()),
        "right": sum(n for (want, got), n in answered.items() if want == got),
        "hidden": sum(hidden.values()),
        "hidden_right": hidden.get(("not_shown", "unknown"), 0),
    }


def _rate(right: int, n: int) -> str:
    if n == 0:
        return "0 clips, no evidence either way"
    lo, hi = wilson(right, n)
    return f"{right}/{n} (95% interval {lo:.0%} to {hi:.0%})"


def main():
    ap = argparse.ArgumentParser(description="Score detected outcomes against labels.")
    ap.add_argument("labels")
    ap.add_argument("--outputs", default="outputs")
    args = ap.parse_args()

    with open(args.labels, newline="") as fh:
        labels = {r["clip"]: r["outcome"] for r in csv.DictReader(fh)}
    bad = sorted({v for v in labels.values()} - set(LABELS))
    if bad:
        raise SystemExit(f"Unknown outcome labels {bad}; use {', '.join(LABELS)}")

    unclear = sorted(c for c, v in labels.items() if v == "unclear")
    labels = {c: v for c, v in labels.items() if v != "unclear"}

    detected = {}
    for clip in labels:
        path = Path(args.outputs) / clip / "report.json"
        if path.exists():
            report = json.loads(path.read_text())
            if "outcome" in report:      # older reports: re-run main.py
                detected[clip] = report["outcome"]["result"]

    s = score(labels, detected)
    for clip in sorted(detected):
        print(f"{clip}: labelled {labels[clip]}, detected {detected[clip]}")
    print(f"\nEnding shown, and the detector answered: right on {_rate(s['right'], s['answered'])}")
    print(f"Ending shown, but it said unknown:       {s['ended'] - s['answered']} of {s['ended']}")
    print(f"Ending not shown, and it said so:        {_rate(s['hidden_right'], s['hidden'])}")
    if unclear:
        print(f"Left out, unclear even to a person:      {', '.join(unclear)}")
    if s["missing"]:
        print(f"No report yet for: {', '.join(s['missing'])}")


if __name__ == "__main__":
    main()
