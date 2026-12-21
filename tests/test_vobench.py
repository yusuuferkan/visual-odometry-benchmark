import json

import cv2
import numpy as np
import pytest

from vobench import frontends
from vobench.cli import main
from vobench.evaluation import ate, match_to_groundtruth, rpe, umeyama
from vobench.odometry import backproject, essential_motion, pnp_motion, run
from vobench.tum import (
    Camera,
    Sequence,
    associate,
    camera_for,
    matrix_to_quat,
    pose_matrix,
    quat_to_matrix,
    read_file_list,
    save_tum_trajectory,
)

CAM = Camera(500.0, 500.0, 160.0, 120.0)


def _rot(axis: str, deg: float) -> np.ndarray:
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# ---------------------------------------------------------------- TUM parsing
def test_read_file_list_and_associate(tmp_path):
    f = tmp_path / "rgb.txt"
    f.write_text("# comment\n1.00 rgb/1.png\n1.03 rgb/2.png\n\n1.07 rgb/3.png\n")
    rows = read_file_list(f)
    assert [t for t, _ in rows] == [1.0, 1.03, 1.07]
    assert rows[0][1] == ["rgb/1.png"]
    pairs = associate([1.0, 1.03, 1.07], [1.005, 1.031, 1.2], max_diff=0.02)
    assert pairs == [(0, 0), (1, 1)]


def test_associate_is_one_to_one():
    # Both a-timestamps are close to b[0]; only the closer one may take it.
    assert associate([1.000, 1.010], [1.008], max_diff=0.02) == [(1, 0)]


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_matrix(*q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0)
        q2 = matrix_to_quat(R)
        assert np.allclose(quat_to_matrix(*q2), R, atol=1e-9)


def test_camera_for():
    assert camera_for("rgbd_dataset_freiburg1_desk").fx == 517.3
    with pytest.raises(ValueError):
        camera_for("kitti_00")


# ------------------------------------------------------------------ metrics
def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    R = _rot("z", 30) @ _rot("x", 10)
    dst = 2.5 * (R @ src.T).T + np.array([1.0, -2.0, 0.5])
    s, R2, t = umeyama(src, dst, with_scale=True)
    assert s == pytest.approx(2.5)
    assert np.allclose(R2, R)
    assert np.allclose(t, [1.0, -2.0, 0.5])
    with pytest.raises(ValueError):
        umeyama(src[:2], dst[:2])


def test_ate_is_zero_after_rigid_motion():
    rng = np.random.default_rng(2)
    gt = rng.normal(size=(30, 3))
    est = (_rot("y", 40) @ gt.T).T + 3.0
    assert ate(est, gt)["rmse"] < 1e-9
    # A pure scale error is invisible only to the similarity alignment.
    assert ate(0.5 * gt, gt)["rmse"] > 0.1
    assert ate(0.5 * gt, gt, with_scale=True)["rmse"] < 1e-9


def test_rpe_detects_drift():
    times = np.arange(0, 5, 0.1)
    gt = [pose_matrix(t, 0, 0, 0, 0, 0, 1) for t in times]
    assert rpe(gt, gt, times)["trans_rmse"] < 1e-12
    drift = [pose_matrix(1.1 * t, 0, 0, 0, 0, 0, 1) for t in times]
    r = rpe(drift, gt, times, delta_s=1.0)
    assert r["trans_rmse"] == pytest.approx(0.1, abs=0.02)
    assert r["rot_rmse_deg"] == pytest.approx(0.0, abs=1e-6)
    assert rpe(gt[:3], gt[:3], times[:3], delta_s=10)["pairs"] == 0


def test_match_to_groundtruth():
    assert match_to_groundtruth([1.0, 2.0, 3.5], [0.99, 2.03, 3.0], max_diff=0.02) == [(0, 0)]


# --------------------------------------------------------------- geometry
def _project(X, R, t):
    Xc = (R @ X.T).T + t
    return (Xc[:, :2] / Xc[:, 2:]) * [CAM.fx, CAM.fy] + [CAM.cx, CAM.cy], Xc


def test_pnp_motion_recovers_pose():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), rng.uniform(2, 4, 200)])
    R, t = _rot("y", 3) @ _rot("x", -2), np.array([0.05, -0.02, 0.03])
    px, _ = _project(X, R, t)
    px[:20] += rng.uniform(-40, 40, size=(20, 2))  # 10 % outliers
    T, n = pnp_motion(X, px, CAM)
    assert n >= 170
    assert np.allclose(T[:3, :3], R, atol=1e-3)
    assert np.allclose(T[:3, 3], t, atol=1e-3)
    assert pnp_motion(X[:3], px[:3], CAM) == (None, 0)


def test_essential_motion_recovers_direction():
    rng = np.random.default_rng(4)
    X = np.column_stack([rng.uniform(-2, 2, 300), rng.uniform(-2, 2, 300), rng.uniform(3, 8, 300)])
    R, t = _rot("y", 2), np.array([0.3, 0.0, 0.1])
    p0, _ = _project(X, np.eye(3), np.zeros(3))
    p1, _ = _project(X, R, t)
    T, n = essential_motion(p0, p1, CAM)
    assert n > 250
    assert np.allclose(T[:3, :3], R, atol=1e-3)
    assert np.allclose(T[:3, 3], t / np.linalg.norm(t), atol=1e-2)


def test_essential_motion_with_tiny_baseline():
    """1 cm of motion with the scene 2-4 m away: far beyond recoverPose's default 50-baseline cut-off."""
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.uniform(-1.5, 1.5, 400), rng.uniform(-1, 1, 400), rng.uniform(2, 4, 400)])
    t = np.array([0.01, 0.0, 0.0])
    p0, _ = _project(X, np.eye(3), np.zeros(3))
    p1, _ = _project(X, np.eye(3), t)
    T, n = essential_motion(p0, p1, CAM)
    assert T is not None and n > 300
    assert np.allclose(T[:3, 3], [1, 0, 0], atol=0.05)


def test_degenerate_input_is_a_failure_not_a_crash():
    p = np.tile([[100.0, 100.0]], (20, 1))
    assert essential_motion(p, p, CAM) == (None, 0)
    X = np.tile([[0.0, 0.0, 2.0]], (20, 1))
    T, n = pnp_motion(X, p, CAM)
    assert T is None and n == 0


def test_backproject_uses_depth_and_drops_invalid():
    depth = np.full((240, 320), 2.0, np.float32)
    depth[0, 0] = 0.0
    pts = np.array([[160.0, 120.0], [0.0, 0.0], [260.0, 120.0]])
    X, valid = backproject(pts, depth, CAM)
    assert valid.tolist() == [True, False, True]
    assert np.allclose(X[0], [0, 0, 2])
    assert np.allclose(X[1], [100 / 500 * 2, 0, 2])


# ----------------------------------------------------- synthetic sequence
def _texture(h=480, w=1400, seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(h // 8, w // 8), dtype=np.uint8)
    tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(tex, (3, 3), 0)


@pytest.fixture()
def synthetic_sequence(tmp_path):
    """Camera sliding sideways in front of a textured wall at 2 m.

    With fx = 517.3 a 4-pixel image shift corresponds to 4 * 2 / 517.3 = 1.55 cm of motion.
    The sequence is named like a freiburg3 sequence so the code picks a camera with no
    distortion; the intrinsics are then those of freiburg3.
    """
    root = tmp_path / "rgbd_dataset_freiburg3_synthetic"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    tex = _texture()
    fx, depth_m, shift = 535.4, 2.0, 4
    rgb_lines, depth_lines, gt_lines = [], [], []
    for k in range(25):
        t = 1.0 + k / 30
        x0 = 100 + k * shift
        cv2.imwrite(str(root / "rgb" / f"{t:.6f}.png"), tex[:, x0 : x0 + 640])
        cv2.imwrite(str(root / "depth" / f"{t:.6f}.png"), np.full((480, 640), int(depth_m * 5000), np.uint16))
        rgb_lines.append(f"{t:.6f} rgb/{t:.6f}.png")
        depth_lines.append(f"{t + 0.001:.6f} depth/{t:.6f}.png")
        gt_lines.append(f"{t:.6f} {k * shift * depth_m / fx:.6f} 0 0 0 0 0 1")
    (root / "rgb.txt").write_text("\n".join(rgb_lines) + "\n")
    (root / "depth.txt").write_text("\n".join(depth_lines) + "\n")
    (root / "groundtruth.txt").write_text("\n".join(gt_lines) + "\n")
    return root


def test_sequence_loading(synthetic_sequence):
    seq = Sequence(synthetic_sequence)
    assert len(seq) == 25
    assert len(seq.gt_poses) == 25
    assert seq.frames[0].rgb.is_file() and seq.frames[0].depth.is_file()


@pytest.mark.parametrize("name", ["orb", "sift", "klt"])
def test_frontends_find_the_shift(synthetic_sequence, name):
    seq = Sequence(synthetic_sequence)
    a = cv2.imread(str(seq.frames[0].rgb), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(seq.frames[1].rgb), cv2.IMREAD_GRAYSCALE)
    p0, p1 = frontends.build(name).match(a, b)
    assert len(p0) > 50
    shift = np.median(p0[:, 0] - p1[:, 0])
    assert shift == pytest.approx(4.0, abs=0.3)


def test_unknown_frontend():
    with pytest.raises(ValueError):
        frontends.build("superpoint")


@pytest.mark.parametrize("name", ["orb", "klt"])
def test_rgbd_vo_on_synthetic_sequence(synthetic_sequence, name):
    seq = Sequence(synthetic_sequence)
    res = run(seq.frames, seq.camera, frontends.build(name), "rgbd")
    assert res.failures == 0
    est = np.array([T[:3, 3] for T in res.poses])
    gt = np.array([T[:3, 3] for T in seq.gt_poses])
    # 36 cm of motion. ORB keypoints from coarse pyramid levels are less precisely
    # located than KLT corners, so allow about 1 cm of error and 7 % of end-point drift.
    assert ate(est, gt)["rmse"] < 0.01
    assert est[-1, 0] == pytest.approx(gt[-1, 0], rel=0.07)


def test_run_validates_arguments(synthetic_sequence):
    seq = Sequence(synthetic_sequence)
    with pytest.raises(ValueError):
        run(seq.frames, seq.camera, frontends.build("orb"), "stereo")
    with pytest.raises(ValueError):
        run(seq.frames, seq.camera, frontends.build("orb"), "mono")


def test_cli_benchmark(synthetic_sequence, tmp_path, capsys):
    out = tmp_path / "results"
    assert main(["benchmark", str(synthetic_sequence), "--frontends", "orb", "klt",
                 "--backends", "rgbd", "mono", "--out", str(out)]) == 0
    data = json.loads((out / "benchmark.json").read_text())
    runs = data["rgbd_dataset_freiburg3_synthetic"]
    assert set(runs) == {"orb+rgbd", "klt+rgbd", "orb+mono", "klt+mono"}
    assert runs["klt+rgbd"]["ate_rmse_m"] < 0.01
    assert (out / "rgbd_dataset_freiburg3_synthetic_orb_rgbd.txt").is_file()

    assert main(["run", str(synthetic_sequence), "--frontend", "klt", "--max-frames", "10",
                 "--out", str(tmp_path / "one")]) == 0
    lines = (tmp_path / "one" / "klt_rgbd.txt").read_text().splitlines()
    assert len(lines) == 11  # header + 10 poses


def test_save_trajectory_round_trip(tmp_path):
    T = pose_matrix(1, 2, 3, *matrix_to_quat(_rot("z", 20)))
    save_tum_trajectory(tmp_path / "t.txt", [0.5], [T])
    (t, v), = read_file_list(tmp_path / "t.txt")
    assert t == 0.5
    assert np.allclose(pose_matrix(*map(float, v)), T, atol=1e-6)
