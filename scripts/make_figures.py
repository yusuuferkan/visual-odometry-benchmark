"""Figures and a Markdown table from benchmark.json files.

Usage:
    python scripts/make_figures.py runs/step1/benchmark.json runs/xyz_step1/benchmark.json --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
COLORS = {"orb": "#1f77b4", "sift": "#2ca02c", "klt": "#d62728"}


def short(seq: str) -> str:
    return seq.replace("rgbd_dataset_", "")


def trajectories(seq: str, runs: dict, backend: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    gt = None
    for key, m in runs.items():
        fe, be = key.split("+")
        if be != backend:
            continue
        xyz = np.array(m["aligned_xyz"])
        gt = np.array(m["gt_xyz"])
        ax.plot(xyz[:, 0], xyz[:, 1], color=COLORS[fe], lw=1.2,
                label=f"{fe.upper()} (ATE {m['ate_rmse_m'] * 100:.1f} cm)")
    if gt is not None:
        ax.plot(gt[:, 0], gt[:, 1], color="black", lw=2, ls="--", label="ground truth", zorder=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title = "RGB-D (PnP)" if backend == "rgbd" else "monocular (oracle scale, Sim(3) aligned)"
    ax.set_title(f"{short(seq)}: {title}, top view")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"trajectory_{short(seq)}_{backend}.png")
    plt.close(fig)


def error_over_time(seq: str, runs: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3))
    for key, m in runs.items():
        fe, be = key.split("+")
        if be != "rgbd":
            continue
        t = np.array(m["times"])
        err = np.linalg.norm(np.array(m["aligned_xyz"]) - np.array(m["gt_xyz"]), axis=1)
        ax.plot(t - t[0], err * 100, color=COLORS[fe], lw=1, label=fe.upper())
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [cm]")
    ax.set_title(f"{short(seq)}: RGB-D position error after alignment")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"error_{short(seq)}.png")
    plt.close(fig)


def table(all_results: dict[str, dict]) -> str:
    rows = ["| Sequence | Step | Front end | Back end | ATE RMSE [cm] | RPE [cm/s] | RPE [deg/s] | Inliers | ms / frame | Failed steps |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, res in all_results.items():
        step = label.split("@")[1]
        for seq, runs in res.items():
            for key, m in runs.items():
                fe, be = key.split("+")
                rows.append(
                    f"| {short(seq)} | {step} | {fe.upper()} | {be} | {m['ate_rmse_m'] * 100:.1f} | "
                    f"{m['rpe_trans_m_per_s'] * 100:.1f} | {m['rpe_rot_deg_per_s']:.2f} | {m['mean_inliers']:.0f} | "
                    f"{m['ms_per_frame']:.0f} | {m['failures']} |"
                )
    return "\n".join(rows) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("benchmarks", nargs="+", help="benchmark.json files; the step is read from a 'stepN' in the path")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    figs = a.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for path in a.benchmarks:
        path = Path(path)
        step = next((part.split("step")[-1] for part in path.parts if "step" in part), "1")
        res = json.loads(path.read_text())
        all_results[f"{path.parent.name}@{step}"] = res
        if step == "1":
            for seq, runs in res.items():
                trajectories(seq, runs, "rgbd", figs)
                trajectories(seq, runs, "mono", figs)
                error_over_time(seq, runs, figs)
    (a.out / "results.md").write_text(table(all_results))
    slim = {k: {s: {r: {m: v for m, v in d.items() if m not in ("aligned_xyz", "gt_xyz", "times")}
                    for r, d in runs.items()} for s, runs in res.items()} for k, res in all_results.items()}
    (a.out / "results.json").write_text(json.dumps(slim, indent=2))
    print((a.out / "results.md").read_text())


if __name__ == "__main__":
    main()
