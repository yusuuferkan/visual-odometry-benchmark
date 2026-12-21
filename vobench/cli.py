"""Command line interface: ``vobench run`` and ``vobench benchmark``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import frontends
from .evaluation import ate, match_to_groundtruth, rpe
from .odometry import run
from .tum import Sequence, save_tum_trajectory


def gt_for_frames(seq: Sequence, times) -> tuple[list[int], list[int]]:
    pairs = match_to_groundtruth(times, seq.gt_times)
    return [i for i, _ in pairs], [j for _, j in pairs]


def evaluate_run(seq: Sequence, res, mono: bool) -> dict:
    est_idx, gt_idx = gt_for_frames(seq, res.timestamps)
    if len(est_idx) < 3:
        raise SystemExit("fewer than 3 estimated poses have ground truth")
    est = [res.poses[i] for i in est_idx]
    gt = [seq.gt_poses[j] for j in gt_idx]
    times = [res.timestamps[i] for i in est_idx]
    a = ate(np.array([T[:3, 3] for T in est]), np.array([T[:3, 3] for T in gt]), with_scale=mono)
    r = rpe(est, gt, times, delta_s=1.0)
    secs = np.array(res.seconds) if res.seconds else np.zeros(1)
    return {
        "ate_rmse_m": a["rmse"],
        "ate_median_m": a["median"],
        "ate_max_m": a["max"],
        "rpe_trans_m_per_s": r["trans_rmse"],
        "rpe_rot_deg_per_s": r["rot_rmse_deg"],
        "frames": len(res.poses),
        "failures": res.failures,
        "mean_inliers": float(np.mean(res.inliers)) if res.inliers else 0.0,
        "mean_matches": float(np.mean(res.matches)) if res.matches else 0.0,
        "ms_per_frame": float(secs.mean() * 1000),
        "aligned_xyz": a["aligned"].tolist(),
        "gt_xyz": [T[:3, 3].tolist() for T in gt],
        "times": times,
    }


def oracle_steps(seq: Sequence, frames) -> list[float]:
    """Ground truth distance between consecutive frames (for the monocular back end)."""
    times = [f.timestamp for f in frames]
    gt = np.asarray(seq.gt_times)
    pos = []
    for t in times:
        j = int(np.clip(np.searchsorted(gt, t), 1, len(gt) - 1))
        j = j if abs(gt[j] - t) < abs(gt[j - 1] - t) else j - 1
        pos.append(seq.gt_poses[j][:3, 3])
    return [float(np.linalg.norm(pos[k] - pos[k - 1])) for k in range(1, len(pos))]


def first_gt_pose(seq: Sequence, t: float) -> np.ndarray:
    j = int(np.argmin(np.abs(np.asarray(seq.gt_times) - t)))
    return seq.gt_poses[j]


def run_one(seq: Sequence, frontend: str, backend: str, max_frames: int | None, step: int) -> tuple:
    frames = seq.frames[:max_frames] if max_frames else seq.frames
    used = frames[::step]
    steps = oracle_steps(seq, used) if backend == "mono" else None
    res = run(frames, seq.camera, frontends.build(frontend), backend,
              initial_pose=first_gt_pose(seq, frames[0].timestamp), gt_step_lengths=steps, step=step)
    return res, evaluate_run(seq, res, mono=backend == "mono")


def cmd_run(args) -> int:
    seq = Sequence(args.sequence)
    res, m = run_one(seq, args.frontend, args.backend, args.max_frames, args.step)
    print(f"{seq.name} {args.frontend}+{args.backend}: ATE {m['ate_rmse_m'] * 100:.1f} cm, "
          f"RPE {m['rpe_trans_m_per_s'] * 100:.1f} cm/s {m['rpe_rot_deg_per_s']:.2f} deg/s, "
          f"{m['ms_per_frame']:.0f} ms/frame, {m['failures']} failures")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        save_tum_trajectory(out / f"{args.frontend}_{args.backend}.txt", res.timestamps, res.poses)
    return 0


def cmd_benchmark(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for seq_path in args.sequences:
        seq = Sequence(seq_path)
        results[seq.name] = {}
        for backend in args.backends:
            for fe in args.frontends:
                res, m = run_one(seq, fe, backend, args.max_frames, args.step)
                save_tum_trajectory(out / f"{seq.name}_{fe}_{backend}.txt", res.timestamps, res.poses)
                results[seq.name][f"{fe}+{backend}"] = m
                print(f"{seq.name:32s} {fe:4s}+{backend:4s}  ATE {m['ate_rmse_m'] * 100:6.1f} cm  "
                      f"RPE {m['rpe_trans_m_per_s'] * 100:5.1f} cm/s {m['rpe_rot_deg_per_s']:5.2f} deg/s  "
                      f"inliers {m['mean_inliers']:6.0f}  {m['ms_per_frame']:5.0f} ms  fail {m['failures']}",
                      flush=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'benchmark.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vobench", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run one front end / back end on one sequence")
    r.add_argument("sequence")
    r.add_argument("--frontend", choices=sorted(frontends.FRONTENDS), default="orb")
    r.add_argument("--backend", choices=["rgbd", "mono"], default="rgbd")
    r.add_argument("--max-frames", type=int)
    r.add_argument("--step", type=int, default=1, help="use every n-th frame")
    r.add_argument("--out", help="folder for the estimated trajectory (TUM format)")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("benchmark", help="all combinations on one or more sequences")
    b.add_argument("sequences", nargs="+")
    b.add_argument("--frontends", nargs="+", default=["orb", "sift", "klt"])
    b.add_argument("--backends", nargs="+", default=["rgbd", "mono"])
    b.add_argument("--max-frames", type=int)
    b.add_argument("--step", type=int, default=1)
    b.add_argument("--out", default="results")
    b.set_defaults(func=cmd_benchmark)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
