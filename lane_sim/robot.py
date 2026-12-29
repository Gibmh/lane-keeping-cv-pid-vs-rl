"""Động học xe 2 bánh vi sai.

    v = (v_R + v_L) / 2        omega = (v_R - v_L) / L
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class RobotConfig:
    wheel_base: float = 0.16      # L, khoảng cách 2 bánh [m]
    v_max: float = 0.5            # vận tốc dài tối đa được phép ra lệnh [m/s]
    omega_max: float = 4.0        # vận tốc góc tối đa được phép ra lệnh [rad/s]
    wheel_speed_max: float = 0.7  # giới hạn vật lý của mỗi bánh [m/s]
    motor_tau: float = 0.10       # hằng số thời gian (trễ bậc 1) của động cơ [s]


class DiffDriveRobot:
    def __init__(self, cfg: RobotConfig | None = None):
        self.cfg = cfg or RobotConfig()
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x, y, theta):
        self.x, self.y, self.theta = float(x), float(y), float(theta)
        self.vl = self.vr = 0.0

    @property
    def v(self):
        return 0.5 * (self.vr + self.vl)

    @property
    def omega(self):
        return (self.vr - self.vl) / self.cfg.wheel_base

    def command_to_wheels(self, v, omega):
        """(v, omega) -> (v_L, v_R), có giới hạn. Mọi bộ điều khiển đều đi qua đây."""
        c = self.cfg
        v = float(np.clip(v, 0.0, c.v_max))
        omega = float(np.clip(omega, -c.omega_max, c.omega_max))
        half = 0.5 * omega * c.wheel_base
        m = c.wheel_speed_max
        return float(np.clip(v - half, -m, m)), float(np.clip(v + half, -m, m))

    def step(self, v_cmd, omega_cmd, dt, substeps=5):
        tl, tr = self.command_to_wheels(v_cmd, omega_cmd)
        h = dt / substeps
        k = 1.0 - np.exp(-h / self.cfg.motor_tau)
        for _ in range(substeps):
            self.vl += k * (tl - self.vl)
            self.vr += k * (tr - self.vr)
            v, w = self.v, self.omega
            mid = self.theta + 0.5 * w * h
            self.x += v * np.cos(mid) * h
            self.y += v * np.sin(mid) * h
            self.theta += w * h
        self.theta = float((self.theta + np.pi) % (2 * np.pi) - np.pi)
