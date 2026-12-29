"""Môi trường Gymnasium: xe vi sai bám lane bằng ảnh camera trước.

Quan sát : ảnh BGR uint8 (120, 160, 3)
Hành động: [v, omega] theo đơn vị thật [m/s, rad/s]
info     : giá trị thật (d, psi, ...) - CHỈ dùng để chấm điểm / làm nhãn lúc train.
"""
import cv2
import gymnasium as gym
import numpy as np

from .camera import CameraModel
from .robot import DiffDriveRobot, RobotConfig
from .track import LANE_WIDTH, Track

PERTURBATIONS = ("light", "shadow", "noise", "missing", "clutter")
OFF_LANE_TIMEOUT = 3.0     # s liên tục ngoài lane -> thất bại
OFF_TRACK_DIST = 0.60      # m, lệch quá mức này -> thất bại ngay


class LaneEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, difficulty="medium", perturb=None, start="center",
                 dt=0.05, max_time=90.0, robot_cfg: RobotConfig | None = None,
                 render_mode="rgb_array"):
        self.difficulty, self.start, self.dt, self.max_time = difficulty, start, dt, max_time
        self.perturb = dict(perturb or {})
        unknown = set(self.perturb) - set(PERTURBATIONS)
        if unknown:
            raise ValueError(f"Nhiễu không hợp lệ: {unknown}; chọn trong {PERTURBATIONS}")
        self.render_mode = render_mode
        self.robot = DiffDriveRobot(robot_cfg)
        self.camera = CameraModel()
        c = self.robot.cfg
        self.observation_space = gym.spaces.Box(
            0, 255, (self.camera.height, self.camera.width, 3), np.uint8)
        self.action_space = gym.spaces.Box(
            np.array([0, -c.omega_max], np.float32),
            np.array([c.v_max, c.omega_max], np.float32))

    def reset(self, *, seed=None, options=None):
        """seed quyết định cả đường lẫn vị trí xuất phát (không phụ thuộc mức nhiễu)."""
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 1000))   # 0..999: map train
        self.track = Track(seed, self.difficulty)
        self.map_img = self.track.render_map(self.perturb)
        rng = np.random.default_rng([seed, 5])
        self._noise_rng = np.random.default_rng([seed, 6])
        self._light_phase = rng.uniform(0, 2 * np.pi)
        i = int(rng.integers(self.track.n))
        if self.start == "recovery":         # xuất phát lệch / nằm ngoài lane
            d0 = rng.choice([-1, 1]) * rng.uniform(0.10, 0.28)
            psi0 = np.radians(rng.uniform(-35, 35))
        else:
            d0, psi0 = rng.uniform(-0.03, 0.03), np.radians(rng.uniform(-8, 8))
        self.robot.reset(*self.track.pose_at(i, d0, psi0))
        self.idx, self.t, self.progress, self.off_time = i, 0.0, 0.0, 0.0
        self.last_omega_cmd = 0.0
        self.trail = [(self.robot.x, self.robot.y)]
        self._measure()
        self.obs = self._observe()
        return self.obs, self._info()

    def step(self, action):
        c = self.robot.cfg
        v = float(np.clip(action[0], 0, c.v_max))
        w = float(np.clip(action[1], -c.omega_max, c.omega_max))
        self.robot.step(v, w, self.dt)
        self.t += self.dt
        old = self.idx
        self._measure()
        n = self.track.n
        delta = ((self.idx - old + n // 2) % n - n // 2) * self.track.ds
        self.progress += delta
        self.trail.append((self.robot.x, self.robot.y))

        in_lane = abs(self.d) <= LANE_WIDTH / 2
        self.off_time = 0.0 if in_lane else self.off_time + self.dt
        failed = (self.off_time >= OFF_LANE_TIMEOUT or abs(self.d) > OFF_TRACK_DIST
                  or self.progress < -0.5)
        success = not failed and self.progress >= self.track.length
        truncated = not (failed or success) and self.t >= self.max_time - 1e-9

        # Reward dự kiến cho giai đoạn RL: tiến dọc lane, phạt lệch tâm/góc/đánh lái giật
        reward = (delta / (c.v_max * self.dt)
                  - 0.5 * min(abs(self.d) / (LANE_WIDTH / 2), 2.0)
                  - 0.2 * abs(self.psi)
                  - 0.05 * abs(w - self.last_omega_cmd) / c.omega_max
                  - (10.0 if failed else 0.0))
        self.last_omega_cmd = w
        self.obs = self._observe()
        info = self._info()
        info.update(success=success, failed=failed, in_lane=in_lane)
        return self.obs, float(reward), bool(failed or success), truncated, info

    def _measure(self):
        hint = None if self.t == 0 else self.idx
        self.idx, self.d = self.track.locate(self.robot.x, self.robot.y, hint)
        psi = self.robot.theta - self.track.heading[self.idx]
        self.psi = float((psi + np.pi) % (2 * np.pi) - np.pi)

    def _info(self):
        return dict(d=self.d, psi=self.psi, v=self.robot.v, omega=self.robot.omega,
                    curvature=float(self.track.curvature[self.idx]),
                    progress=self.progress / self.track.length, t=self.t)

    def _observe(self):
        T = self.track.robot_to_map(self.robot.x, self.robot.y, self.robot.theta)
        img = self.camera.render(self.map_img, T)
        light, noise = self.perturb.get("light", 0), self.perturb.get("noise", 0)
        if light:                            # tối dần + một phía bị chói, vệt sáng trôi chậm
            h, w = img.shape[:2]
            cx = w * (0.5 + 0.5 * np.sin(self._light_phase + 0.5 * self.t))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            glare = np.exp(-((xx - cx) ** 2 + (yy - 0.55 * h) ** 2) / (2 * (0.22 * w) ** 2))
            f = img * (1 - 0.2 * light) + glare[..., None] * 60 * light
            img = np.clip(f, 0, 255).astype(np.uint8)
        if noise:
            img = cv2.GaussianBlur(img, (0, 0), 0.4 * noise)
            n = self._noise_rng.normal(0, 12 * noise, img.shape)
            img = np.clip(img + n, 0, 255).astype(np.uint8)
        return img

    def render(self):
        """Bản đồ nhìn từ trên, kèm xe và vết đi."""
        img = self.map_img.copy()
        tr = np.round(self.track.to_px(self.trail)).astype(np.int32)
        cv2.polylines(img, [tr], False, (255, 160, 40), 3, cv2.LINE_AA)
        T = self.track.robot_to_map(self.robot.x, self.robot.y, self.robot.theta)

        def put(pts):
            p = np.c_[np.array(pts, float), np.ones(len(pts))] @ T.T
            return np.round(p[:, :2]).astype(np.int32)
        L = self.robot.cfg.wheel_base / 2
        cv2.fillConvexPoly(img, put([(-.05, -.06), (.12, -.06), (.12, .06), (-.05, .06)]),
                           (60, 90, 235), cv2.LINE_AA)
        for s in (-1, 1):
            cv2.fillConvexPoly(img, put([(-.035, s*L-.012), (.035, s*L-.012),
                                         (.035, s*L+.012), (-.035, s*L+.012)]), (20, 20, 20))
        a, b = put([(.03, 0), (.12, 0)])
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (255, 255, 255), 3, cv2.LINE_AA)
        return img
