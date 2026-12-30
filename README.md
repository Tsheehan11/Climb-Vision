# climb-vision

v1 of a climbing technique analyzer: video in -> annotated video + JSON
report of technique flags out.

Currently implements one heuristic: **center-of-mass-over-base-of-support
violation** — flags stretches where your COM drifts outside your foot
placements (the classic "reaching/leaning away from the wall" fault, and
a strong precursor to falls).

## Setup

```bash
pip install -r requirements.txt

# Download the pose model (not bundled with the pip package)
curl -o pose_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## Usage

```bash
python main.py path/to/climb.mp4
```

Outputs `annotated_output.mp4` (skeleton overlay + on-screen flags) and
`technique_report.json` (structured flag list with timestamps).

**Filming tip:** static camera (tripod or clip mount) behind you, facing the
wall, far enough back to catch your full body through the moves. v1 assumes a
static camera — handheld support (motion compensation) is a planned v2.

## Climb type (experimental)

Each report also has a `climb_type` with two separate labels:

- **Movement**: dynamic if the centre of mass bursts up or sideways faster
  than 2.5 body-lengths per second while a hand is up on the wall, otherwise
  static. For slow-motion clips, pass `--playback-speed` (0.5 for half speed),
  or real leaps will look slow.
- **Wall angle**: slab, vertical or overhang. With the camera behind the
  climber this can't be seen, so enter it: `--wall slab`. If you leave it out,
  the label is `unknown` unless the clip happens to be side-on, where it is
  worked out from the line between a planted foot and the higher hand.

```bash
python main.py path/to/climb.mp4 --wall overhang
```

Checked on 24 stock clips from mixed camera angles, labelled by eye before the
rules were written (`analysis/climb_type_labels.csv`,
`analysis/climb_type_results.csv`):

| Label | Clips | Right | Wrong | No answer |
|---|---|---|---|---|
| Static, filmed from behind | 7 | 5 | 0 | 2 |
| Static, other angles | 13 | 11 | 1 | 1 |
| Dynamic | 3 | 0 | 3 | 0 |
| Overhang, not entered by hand | 10 | 7 | 0 | 3 |
| Vertical, not entered by hand | 5 | 0 | 0 | 5 |

A second check used footage the rules were not built on: the 22 climbs of
[The Way Up](https://doi.org/10.5281/zenodo.15196867) (Maschek and Schedl, 2025,
CC BY 4.0). They are filmed from behind at normal speed, by 10 climbers on two
routes up one vertical wall. With no rule changes:

- **Movement:** all 22 are called static, with no false dynamic moves in about
  26 minutes of video. The dataset's hold records support that: apart from short
  gaps in 4 climbs, a hand is always on a hold.
- **Wall angle:** 1 is correctly called vertical, 21 get no answer, 0 are wrong.

Per-clip results are in `analysis/climb_type_results_wayup.csv`.

What this does and does not show:

- **Spotting dynamic moves is not proven.** No clip shows a real leap: the
  three "dynamic" ones were labelled for feet cutting loose. Leaps have only
  passed synthetic tests. The clips do show that ordinary climbing filmed from
  behind is not mistaken for a leap.
- Wall angle from behind was tried using the pose model's depth estimate and
  dropped: it put a vertical wall at 45 degrees and an overhanging one at 32.
- The rules were revised after seeing errors on these same clips, so expect
  worse on new footage.

These are hand-written rules, not a trained model: there are no slab clips and
no real leaps to learn from. To repeat the check:
`python scripts/evaluate_climb_type.py path/to/clips/`

## Project structure

```
climb-vision/
├── main.py                  # CLI entry point
├── src/
│   ├── pose_extraction.py   # MediaPipe wrapper: video -> per-frame keypoints
│   ├── features.py          # keypoints -> climbing-specific technique metrics
│   ├── climb_type.py        # keypoints -> wall angle and static/dynamic (experimental)
│   └── overlay.py           # draws skeleton + flags back onto the video
└── requirements.txt
```

## Roadmap

**v1 (this)** — static camera, rule-based COM-over-base flagging, skeleton
overlay + JSON report.

**v1.x** — more heuristics:
- hip rotation angle (flagging / twist-lock detection)
- dead-point / contact-time analysis (how long a hand hovers before committing)
- fall/dismount detection (sudden vertical hip velocity spike) to
  auto-segment attempts from a longer recording session

**v2** — handheld camera support via optical-flow-based motion compensation,
so metrics stay valid without a tripod.

**v3** — ML layer once there's enough footage:
- small classifier (MLP / 1D-CNN over joint-angle time series) trained on
  your own labeled clips to replace/augment the hand-written heuristics
- movement embeddings for similarity search across your climbing history
  ("find the move most similar to this one")

## Notes

- All feature thresholds are normalized by body scale (shoulder-to-hip
  distance) rather than raw pixels, so they hold up across different
  distances from the camera.
- The COM estimate (60% hip midpoint / 40% shoulder midpoint) is a
  reasonable approximation, not a full segmental biomechanical model —
  good enough to get useful signal, worth revisiting if flags feel
  systematically off in either direction once you test on real footage.
- Reference: Jerry Qu (Stanford CS231n), "Using Pose Estimation to Analyze
  Rock Climbing Technique" — used ViTPose + YOLOv8, worth a skim for what
  metrics correlated with skill level in their data.

## License

MIT. See [LICENSE](LICENSE).
