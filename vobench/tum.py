"""Reading TUM RGB-D sequences (https://cvg.cit.tum.de/data/datasets/rgbd-dataset).

A sequence folder contains ``rgb.txt``, ``depth.txt`` and ``groundtruth.txt`` plus the
``rgb/`` and ``depth/`` images. Depth PNGs are 16-bit, already registered to the RGB
camera, with 5000 units per metre.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEPTH_SCALE = 5000.0


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist, dtype=np.float64)


# Calibrations published on the TUM RGB-D "file formats" page.
CAMERAS = {
    "freiburg1": Camera(517.3, 516.5, 318.6, 255.3, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    "freiburg2": Camera(520.9, 521.0, 325.1, 249.7, (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
    "freiburg3": Camera(535.4, 539.2, 320.1, 247.6),
}


def camera_for(sequence: str | Path) -> Camera:
    name = Path(sequence).name
    for key, cam in CAMERAS.items():
        if key in name:
            return cam
    raise ValueError(f"cannot tell the camera from the sequence name {name!r}")


def read_file_list(path: str | Path) -> list[tuple[float, list[str]]]:
    """Parse a TUM list file: ``timestamp value [value ...]`` per line, ``#`` for comments."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            rows.append((float(parts[0]), parts[1:]))
    return rows


def associate(a: list[float], b: list[float], max_diff: float = 0.02) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of two timestamp lists, closest pairs first.

    Returns index pairs ``(i, j)`` sorted by ``a[i]``. Same idea as TUM's ``associate.py``.
    """
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    candidates = []
    for i, t in enumerate(a_arr):
        lo, hi = np.searchsorted(b_arr, [t - max_diff, t + max_diff])
        for j in range(lo, hi):
            d = abs(t - b_arr[j])
            if d <= max_diff:
                candidates.append((d, i, j))
    candidates.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_matrix(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(qx, qy, qz, qw)
    T[:3, 3] = (tx, ty, tz)
    return T


@dataclass
class Frame:
    timestamp: float
    rgb: Path
    depth: Path


class Sequence:
    """RGB-D frames of one sequence, associated by timestamp, plus ground truth poses."""

    def __init__(self, root: str | Path, max_diff: float = 0.02):
        self.root = Path(root)
        rgb = read_file_list(self.root / "rgb.txt")
        depth = read_file_list(self.root / "depth.txt")
        pairs = associate([t for t, _ in rgb], [t for t, _ in depth], max_diff)
        self.frames = [Frame(rgb[i][0], self.root / rgb[i][1][0], self.root / depth[j][1][0]) for i, j in pairs]
        self.camera = camera_for(self.root)
        gt_path = self.root / "groundtruth.txt"
        self.gt_times: list[float] = []
        self.gt_poses: list[np.ndarray] = []
        if gt_path.is_file():
            for t, v in read_file_list(gt_path):
                self.gt_times.append(t)
                self.gt_poses.append(pose_matrix(*map(float, v[:7])))

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def name(self) -> str:
        return self.root.name


def save_tum_trajectory(path: str | Path, timestamps, poses) -> None:
    """Write poses (4x4 camera-to-world) in the TUM ``t tx ty tz qx qy qz qw`` format."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, T in zip(timestamps, poses):
            qx, qy, qz, qw = matrix_to_quat(T[:3, :3])
            f.write(f"{t:.6f} {T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")


def matrix_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix to (qx, qy, qz, qw), with qw >= 0."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        qw, qx, qy, qz = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        qw, qx, qy, qz = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        qw, qx, qy, qz = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        qw, qx, qy, qz = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([qx, qy, qz, qw])
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return tuple(float(v) for v in q)
