"""Trajectory alignment and error metrics (ATE and RPE, as in the TUM benchmark tools)."""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform with ``dst ~ s * R @ src + t`` (Umeyama, 1991).

    ``src`` and ``dst`` are (N, 3). Returns ``(s, R, t)``; ``s`` is 1 unless ``with_scale``.
    """
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("need two (N, 3) arrays with N >= 3")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = xs.var(0).sum()
    # A trajectory that never moves carries no scale information; keep s = 1 then.
    s = float(np.trace(np.diag(D) @ S) / var) if with_scale and var > 1e-12 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def match_to_groundtruth(est_times, gt_times, max_diff: float = 0.02) -> list[tuple[int, int]]:
    """Pairs (estimate index, ground truth index) whose timestamps differ by at most ``max_diff``."""
    gt = np.asarray(gt_times)
    pairs = []
    for i, t in enumerate(est_times):
        j = int(np.searchsorted(gt, t))
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(gt) and abs(gt[k] - t) <= max_diff and (best is None or abs(gt[k] - t) < abs(gt[best] - t)):
                best = k
        if best is not None:
            pairs.append((i, best))
    return pairs


def ate(est_xyz: np.ndarray, gt_xyz: np.ndarray, with_scale: bool = False) -> dict:
    """Absolute trajectory error after the best rigid (or similarity) alignment.

    Returns RMSE, mean, median and max in metres, plus the aligned estimate.
    """
    s, R, t = umeyama(est_xyz, gt_xyz, with_scale)
    aligned = (s * (R @ est_xyz.T)).T + t
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    return {
        "rmse": float(np.sqrt((err**2).mean())),
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "max": float(err.max()),
        "scale": s,
        "aligned": aligned,
        "errors": err,
    }


def _rotation_angle(R: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def rpe(est: list[np.ndarray], gt: list[np.ndarray], times, delta_s: float = 1.0) -> dict:
    """Relative pose error over a fixed time window (drift per ``delta_s`` seconds).

    ``est`` and ``gt`` are matched lists of 4x4 camera-to-world poses. For every frame i the
    partner j is the first frame at least ``delta_s`` later. Returns translational RMSE in
    metres and rotational RMSE in degrees.
    """
    times = np.asarray(times)
    trans, rot = [], []
    for i in range(len(times)):
        j = int(np.searchsorted(times, times[i] + delta_s))
        if j >= len(times):
            break
        d_est = np.linalg.inv(est[i]) @ est[j]
        d_gt = np.linalg.inv(gt[i]) @ gt[j]
        e = np.linalg.inv(d_gt) @ d_est
        trans.append(np.linalg.norm(e[:3, 3]))
        rot.append(np.degrees(_rotation_angle(e[:3, :3])))
    if not trans:
        return {"trans_rmse": float("nan"), "rot_rmse_deg": float("nan"), "pairs": 0}
    trans, rot = np.array(trans), np.array(rot)
    return {
        "trans_rmse": float(np.sqrt((trans**2).mean())),
        "rot_rmse_deg": float(np.sqrt((rot**2).mean())),
        "pairs": len(trans),
    }
