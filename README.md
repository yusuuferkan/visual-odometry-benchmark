# visual-odometry-benchmark

[![CI](https://github.com/yusuuferkan/visual-odometry-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuuferkan/visual-odometry-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A small, readable **frame-to-frame visual odometry** pipeline. It compares three classical feature front ends (**ORB**, **SIFT** and **KLT** optical flow) with two motion back ends (**RGB-D PnP** and **monocular essential matrix**). The pipeline is evaluated on the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) using the standard ATE and RPE metrics.

Why it matters: a drone or robot without GPS (indoors, under bridges, or when GPS is jammed) has to estimate its own motion from a camera. This repo measures how far simple, CPU-only building blocks get you before you reach for a full SLAM system.

<p align="center">
  <img src="results/figures/trajectory_freiburg1_desk_rgbd.png" width="48%" alt="RGB-D trajectories on freiburg1_desk">
  <img src="results/figures/trajectory_freiburg1_desk_mono.png" width="48%" alt="Monocular trajectories on freiburg1_desk">
</p>

## Results

Two handheld Kinect sequences from TUM RGB-D are used:
- `freiburg1_desk`: 23 s of fast motion around an office desk.
- `freiburg1_xyz`: 30 s of slower, mostly translational motion.

Every frame is used (30 Hz), with no keyframes, no bundle adjustment and no loop closure.

**RGB-D back end** (metric scale from the depth camera):

| Sequence | Front end | ATE RMSE | RPE (translation) | RPE (rotation) | Mean inliers | ms / frame |
|---|---|---:|---:|---:|---:|---:|
| freiburg1_desk | ORB | **7.7 cm** | 4.3 cm/s | 2.68 °/s | 743 | 18 |
| | SIFT | 7.9 cm | 3.3 cm/s | 2.09 °/s | 349 | 30 |
| | KLT | 8.0 cm | **3.2 cm/s** | **1.97 °/s** | 375 | **13** |
| freiburg1_xyz | ORB | **4.7 cm** | 3.3 cm/s | 1.69 °/s | 898 | 20 |
| | SIFT | 5.5 cm | **2.2 cm/s** | **1.22 °/s** | 497 | 54 |
| | KLT | 5.6 cm | 2.3 cm/s | 1.24 °/s | 434 | **17** |

**Monocular back end.** A single camera cannot measure scale, so the length of each step is taken from ground truth ("oracle scale"). The trajectory is then aligned with a similarity transform. This is the upper bound for a monocular front end, not something a real system gets for free:

| Sequence | Front end | ATE RMSE | RPE (translation) | RPE (rotation) |
|---|---|---:|---:|---:|
| freiburg1_desk | ORB | 47.2 cm | 28.9 cm/s | 13.15 °/s |
| | SIFT | 31.4 cm | 18.2 cm/s | 8.03 °/s |
| | KLT | **26.5 cm** | **16.2 cm/s** | **7.18 °/s** |
| freiburg1_xyz | ORB | 15.2 cm | 17.1 cm/s | 6.93 °/s |
| | SIFT | 9.1 cm | 12.6 cm/s | 4.65 °/s |
| | KLT | **7.8 cm** | **7.2 cm/s** | **3.25 °/s** |

Definitions:
- **ATE** (absolute trajectory error): RMSE of the camera positions after the best rigid alignment to ground truth (similarity alignment for monocular).
- **RPE** (relative pose error): drift over 1-second windows.

The full table, including runs on every 2nd and every 4th frame, is in [`results/results.md`](results/results.md).

<p align="center"><img src="results/figures/error_freiburg1_desk.png" width="80%" alt="RGB-D position error over time"></p>

### What the results show

- **With depth, all three front ends are close.** On these sequences the error depends more on the frame-to-frame back end than on the features. The differences in ATE are 1 cm or less. **KLT is the fastest** (13–17 ms per frame, including image loading). KLT and SIFT have the lowest drift (RPE), and ORB the lowest ATE. All drift by roughly 2–4 cm per second.
- **Without depth, the front end matters a lot.** In the monocular setup, the camera rotation is estimated from the epipolar geometry of points that moved only a few pixels. Here, how precisely the features are located is what counts. Sub-pixel KLT tracks beat SIFT, and SIFT beats ORB. This is likely because ORB keypoints found on coarse pyramid levels are only located to the nearest pixel at that level. On `freiburg1_desk`, monocular rotational drift is 3–5× higher than with depth, even with perfect scale.
- **Skipping frames helps, up to a point.** With every 2nd frame, the motion between frames is larger, so the pose is better determined and errors add up over fewer steps. RGB-D KLT on `desk` drops from 8.0 to 5.5 cm ATE, and monocular KLT from 26.5 to 18.1 cm. With every 4th frame on the fast `desk` sequence, optical flow loses track during quick turns (KLT RGB-D: 23.4 cm, with one failed step). Descriptor matching (SIFT) copes better with the larger motion.
- **Drift is the limit.** Frame-to-frame odometry never corrects past mistakes. The error curve above grows and shrinks, but it never goes back to zero. A real system adds keyframes, local bundle adjustment and loop closure on top of these parts. ORB-SLAM2 reports about 1.6 cm ATE on `freiburg1_desk` that way.

## How it works

```
frame k-1 ──┐                         ┌── depth k-1 → back-project matched pixels to 3D
            ├─ front end: ORB / SIFT / KLT ─┤
frame k ────┘     (pixel matches)     └── RGB-D:  PnP + RANSAC (2 px), LM refinement → metric pose
                                          mono:   5-point essential matrix + RANSAC (1 px),
                                                  recoverPose, oracle step length
pose_k = pose_{k-1} · motion⁻¹   (if a step fails, the previous motion is reused)
```

Implementation notes:
- **Distortion.** The TUM `freiburg1` camera has noticeable radial distortion. Keypoints are undistorted before the essential-matrix estimation. PnP gets the distortion coefficients directly. Depth is read at the *distorted* pixel, because the depth images are registered to the raw RGB image.
- **Cheirality threshold.** OpenCV's `recoverPose` drops points further than 50 baselines away by default. At 30 fps the baseline is about 1 cm while the scene is 1–3 m away, so nearly every point was discarded and monocular odometry failed on 15–30 % of all frames. Raising the threshold fixed this, and a regression test with a 1 cm baseline at 2–4 m covers it.
- **Robustness.** Degenerate RANSAC samples, which can make OpenCV's five-point solver raise an exception, are treated as failed steps instead of crashing the run.
- **Evaluation.** Timestamps are associated the same way as in TUM's own `associate.py`. Alignment uses Umeyama's method. The metrics are reimplemented and tested against hand-built cases.

## Usage

```bash
git clone https://github.com/yusuuferkan/visual-odometry-benchmark.git
cd visual-odometry-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
scripts/download_data.sh                    # freiburg1_desk + freiburg1_xyz, ~800 MB, CC BY 4.0
```

Run one configuration, or the whole benchmark:

```console
$ vobench run data/rgbd_dataset_freiburg1_desk --frontend klt --backend rgbd --out runs/one
rgbd_dataset_freiburg1_desk klt+rgbd: ATE 8.0 cm, RPE 3.2 cm/s 1.97 deg/s, 13 ms/frame, 0 failures

$ vobench benchmark data/rgbd_dataset_freiburg1_* --step 1 --out runs/step1
$ python scripts/make_figures.py runs/step1/benchmark.json --out results
```

Estimated trajectories are written in the TUM format (`timestamp tx ty tz qx qy qz qw`). They can also be checked with the official TUM tools or with [evo](https://github.com/MichaelGrupp/evo).

The timings were measured on an Apple M1 (OpenCV 5.1, CPU) while other jobs were running. Read them as relative, not absolute.

## Tests

```bash
pytest -q
```

The 23 tests cover:
- TUM parsing and timestamp association
- Quaternion conversions and Umeyama alignment
- ATE and RPE on hand-built trajectories
- PnP and essential-matrix motion on synthetic 3D points with outliers
- Degenerate inputs
- An end-to-end run on a synthetic camera sliding past a textured wall, where every front end has to recover the known motion

## Project layout

```
vobench/
  tum.py         dataset reading, calibration, timestamp association, TUM trajectory files
  frontends.py   ORB, SIFT and KLT matchers
  odometry.py    PnP and essential-matrix back ends, the VO loop
  evaluation.py  Umeyama alignment, ATE, RPE
  cli.py         `vobench run | benchmark`
scripts/         data download, figures and tables
results/         tables (Markdown/JSON) and figures
tests/
```

## Limitations

- These are two sequences from a single sensor, recorded indoors with a handheld camera. Drone footage (fast rotation, motion blur, outdoor depth ranges) will be harder, especially for KLT.
- The monocular results use ground-truth step lengths. Real monocular VO also has to estimate and keep track of scale, which adds scale drift on top of the errors shown here.
- RANSAC is randomised, so repeated runs can differ by a few millimetres of ATE.

## Data and license

The data is the TUM RGB-D benchmark (Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012), licensed CC BY 4.0. It is not included in this repository.

The code is MIT licensed.
