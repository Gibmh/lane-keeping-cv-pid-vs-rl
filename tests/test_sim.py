"""python -m tests.test_sim"""
import numpy as np

from controllers import LaneDetector
from lane_sim import CameraModel, DiffDriveRobot, LaneEnv, RobotConfig, Track


def test_kinematics():
    r = DiffDriveRobot(RobotConfig(motor_tau=1e-6))
    for _ in range(100):                    # v=0.3, w=1 trong 5 s -> cung tròn R=0.3
        r.step(0.3, 1.0, 0.05)
    assert np.allclose([r.x, r.y], [0.3 * np.sin(5), 0.3 * (1 - np.cos(5))], atol=1e-3)


def test_wheels():
    r = DiffDriveRobot()
    vl, vr = r.command_to_wheels(0.3, 2.0)
    assert np.isclose((vl + vr) / 2, 0.3) and np.isclose((vr - vl) / 0.16, 2.0)
    assert max(map(abs, r.command_to_wheels(9, 99))) <= r.cfg.wheel_speed_max


def test_camera():
    c = CameraModel()
    u, v = c.project(0.3, 0.1)
    assert u < c.width / 2 and 0 < v < c.height        # điểm bên trái nằm nửa trái ảnh
    g = c.pixel_to_ground @ [u, v, 1]
    assert np.allclose(g[:2] / g[2], [0.3, 0.1])


def test_track_sign_and_split():
    t = Track(3, "medium")
    x, y, _ = t.pose_at(50, d=0.08)
    i, d = t.locate(x, y)
    assert abs(i - 50) <= 1 and abs(d - 0.08) < 2e-3


def test_reproducible():
    a, _ = LaneEnv("hard", {"shadow": 3, "noise": 2}).reset(seed=7)
    b, _ = LaneEnv("hard", {"shadow": 3, "noise": 2}).reset(seed=7)
    assert (a == b).all()


def test_detector_matches_truth():
    env, err = LaneEnv("easy"), []
    for s in range(10):
        obs, _ = env.reset(seed=s)
        i = env.idx
        for d in (-0.08, 0.0, 0.08):
            env.robot.reset(*env.track.pose_at(i, d, 0.0))
            coef, _ = LaneDetector(env.camera).detect(env._observe())
            # tâm lane thật cách xe 0.25 m phía trước, trong hệ toạ độ xe
            j = (i + int(round(0.25 / env.track.ds))) % env.track.n
            r, p = env.robot, env.track.center[j]
            dx, dy = p[0] - r.x, p[1] - r.y
            X = np.cos(r.theta) * dx + np.sin(r.theta) * dy
            Y = -np.sin(r.theta) * dx + np.cos(r.theta) * dy
            err.append(abs(np.polyval(coef[::-1], X) - Y))
    print(f"  sai số tìm lane: TB {100 * np.mean(err):.2f} cm, max {100 * np.max(err):.2f} cm")
    assert np.max(err) < 0.02


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK ", name)
