"""Frame-to-frame visual odometry.

Two motion back ends share the same front ends:

* ``rgbd``: back-project the matched pixels of the previous frame with its depth image and
  solve PnP with RANSAC against the current frame. The scale is metric.
* ``mono``: essential matrix with RANSAC and ``recoverPose``. A single camera cannot measure
  scale, so each step's translation is rescaled to the ground truth step length. This is the
  usual "oracle scale" setup and shows the best a monocular front end could do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .frontends import FrontEnd
from .tum import DEPTH_SCALE, Camera


def undistort(pts: np.ndarray, cam: Camera) -> np.ndarray:
    """Distorted pixels -> undistorted pixels (same intrinsics, no distortion)."""
    if len(pts) == 0 or not np.any(cam.D):
        return pts.astype(np.float64)
    out = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), cam.K, cam.D, P=cam.K)
    return out.reshape(-1, 2)


def backproject(pts: np.ndarray, depth_m: np.ndarray, cam: Camera,
                min_depth: float = 0.1, max_depth: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """3D points (camera frame, metres) for pixels with valid depth, and the mask of valid pixels.

    Depth is read at the distorted pixel (the depth image is registered to the raw RGB image);
    the ray direction uses the undistorted pixel.
    """
    h, w = depth_m.shape
    u = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    z = depth_m[v, u]
    valid = (z > min_depth) & (z < max_depth)
    und = undistort(pts, cam)
    x = (und[:, 0] - cam.cx) / cam.fx * z
    y = (und[:, 1] - cam.cy) / cam.fy * z
    return np.stack([x, y, z], axis=1)[valid], valid


def pnp_motion(pts3d_prev: np.ndarray, pts2d_curr: np.ndarray, cam: Camera,
               reproj_px: float = 2.0) -> tuple[np.ndarray | None, int]:
    """Transform from the previous camera frame to the current one (4x4), and the inlier count."""
    if len(pts3d_prev) < 6:
        return None, 0
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d_prev.astype(np.float64), pts2d_curr.astype(np.float64), cam.K, cam.D,
            reprojectionError=reproj_px, iterationsCount=200, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None, 0
    if not ok or inliers is None or len(inliers) < 6:
        return None, 0
    idx = inliers.ravel()
    # Refine on inliers only.
    rvec, tvec = cv2.solvePnPRefineLM(pts3d_prev[idx].astype(np.float64), pts2d_curr[idx].astype(np.float64),
                                      cam.K, cam.D, rvec, tvec)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, len(idx)


def essential_motion(p0: np.ndarray, p1: np.ndarray, cam: Camera) -> tuple[np.ndarray | None, int]:
    """Rotation and unit translation from the previous to the current camera, and inlier count."""
    if len(p0) < 8:
        return None, 0
    u0, u1 = undistort(p0, cam), undistort(p1, cam)
    try:
        E, mask = cv2.findEssentialMat(u0, u1, cam.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    except cv2.error:
        # The five-point solver can hit a degenerate polynomial on near-degenerate samples.
        return None, 0
    if E is None or E.shape != (3, 3):
        return None, 0
    # The default cheirality check drops points further than 50 baselines away. At 30 fps the
    # baseline between frames is ~1 cm while the scene is 1-3 m away, so almost every point
    # would be rejected; a large distance threshold avoids that.
    n, R, t, _, _ = cv2.recoverPose(E, u0, u1, cam.K, distanceThresh=1e4, mask=mask)
    if n < 8:
        return None, 0
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T, int(n)


@dataclass
class Result:
    timestamps: list[float] = field(default_factory=list)
    poses: list[np.ndarray] = field(default_factory=list)  # camera-to-world
    inliers: list[int] = field(default_factory=list)
    matches: list[int] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    failures: int = 0


def load_gray(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_depth(path) -> np.ndarray:
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    return d.astype(np.float32) / DEPTH_SCALE


def run(frames, cam: Camera, frontend: FrontEnd, backend: str = "rgbd",
        initial_pose: np.ndarray | None = None, gt_step_lengths: list[float] | None = None,
        step: int = 1) -> Result:
    """Run VO over ``frames`` (objects with ``timestamp``, ``rgb`` and ``depth``).

    When a step fails (too few inliers) the previous motion is reused (constant velocity),
    and the failure is counted.

    For ``backend="mono"`` pass ``gt_step_lengths``: the ground truth distance between
    consecutive used frames, in metres.
    """
    if backend not in ("rgbd", "mono"):
        raise ValueError("backend must be 'rgbd' or 'mono'")
    frames = list(frames)[::step]
    if backend == "mono" and (gt_step_lengths is None or len(gt_step_lengths) != len(frames) - 1):
        raise ValueError("mono back end needs one ground truth step length per frame pair")
    res = Result()
    pose = np.eye(4) if initial_pose is None else initial_pose.copy()
    last_motion = np.eye(4)
    prev_img = load_gray(frames[0].rgb)
    prev_depth = load_depth(frames[0].depth) if backend == "rgbd" else None
    res.timestamps.append(frames[0].timestamp)
    res.poses.append(pose.copy())

    for k in range(1, len(frames)):
        t0 = time.perf_counter()
        img = load_gray(frames[k].rgb)
        p0, p1 = frontend.match(prev_img, img)
        if backend == "rgbd":
            pts3d, valid = backproject(p0, prev_depth, cam)
            motion, n_in = pnp_motion(pts3d, p1[valid], cam)
        else:
            motion, n_in = essential_motion(p0, p1, cam)
            if motion is not None:
                motion[:3, 3] *= gt_step_lengths[k - 1]
        if motion is None:
            res.failures += 1
            motion = last_motion
        # motion maps previous-camera points into the current camera: X_c = M X_p.
        pose = pose @ np.linalg.inv(motion)
        last_motion = motion
        res.seconds.append(time.perf_counter() - t0)
        res.timestamps.append(frames[k].timestamp)
        res.poses.append(pose.copy())
        res.inliers.append(n_in)
        res.matches.append(len(p0))
        prev_img = img
        if backend == "rgbd":
            prev_depth = load_depth(frames[k].depth)
    return res
