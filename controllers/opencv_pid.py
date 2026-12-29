"""Baseline cổ điển: ảnh camera -> OpenCV tìm lane -> PID -> (v, omega).

Chỉ dùng ảnh và thông số hiệu chuẩn camera, KHÔNG đọc trạng thái thật của mô phỏng.

Các bước: ảnh nhìn từ trên (IPM) -> top-hat + màu (trái vàng, phải trắng) -> cửa sổ
trượt cho từng vạch -> khớp đường cong tâm lane y(x) = a + b x + c x^2 -> sai số tại điểm nhìn trước.
"""
from dataclasses import asdict, dataclass, fields
import json

import cv2
import numpy as np

from lane_sim.camera import CameraModel
from lane_sim.track import LANE_WIDTH

BEV_SCALE = 200                    # px/m
X_NEAR, X_FAR, Y_HALF = 0.10, 0.60, 0.50   # vùng quan sát trước xe [m]


@dataclass
class PIDConfig:
    kp: float = 10.0
    ki: float = 0.5
    kd: float = 0.6
    lookahead: float = 0.25        # điểm nhìn trước [m]
    v_max: float = 0.40
    v_min: float = 0.12
    k_slow: float = 0.10           # giảm tốc theo |omega|
    contrast: float = 0.6          # vạch phải sáng hơn nền xung quanh bao nhiêu lần

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


class LaneDetector:
    def __init__(self, camera: CameraModel, contrast=0.6):
        self.contrast = contrast
        self.camera = camera
        s = BEV_SCALE
        self.w, self.h = int(2 * Y_HALF * s), int((X_FAR - X_NEAR) * s)
        # pixel BEV (u, v) -> mặt đất (X, Y): X = X_FAR - v/s,  Y = Y_HALF - u/s
        bev_to_ground = np.array([[0, -1 / s, X_FAR], [-1 / s, 0, Y_HALF], [0, 0, 1.0]])
        self.H = camera.ground_to_pixel @ bev_to_ground
        ones = np.full((camera.height, camera.width), 255, np.uint8)
        fov = cv2.warpPerspective(ones, self.H, (self.w, self.h),
                                  flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        self.fov = cv2.erode(fov, np.ones((7, 7), np.uint8), borderValue=255)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        self.reset()

    def reset(self):
        self.prev = None           # hệ số (a, b, c) của khung hình trước
        self.misses = 0

    def binarize(self, img):
        """Ảnh BGR -> (ảnh nhìn từ trên, mặt nạ vạch vàng, mặt nạ vạch trắng)."""
        bev = cv2.warpPerspective(img, self.H, (self.w, self.h),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        bev = cv2.GaussianBlur(bev, (5, 5), 0)
        value = bev.max(2)
        opened = cv2.morphologyEx(value, cv2.MORPH_OPEN, self.kernel)
        hat = value.astype(np.float32) - opened
        # độ tương phản so với nền ngay cạnh -> chịu được tối và bóng đổ
        line = (hat > self.contrast * (opened + 15.0)) & (hat > 8) & (self.fov > 0)
        f = bev.astype(np.float32)
        sat = (np.minimum(f[..., 1], f[..., 2]) - f[..., 0]) / np.maximum(value, 1)
        masks = []
        for m in (line & (sat > 0.25), line & (sat <= 0.25)):
            m = m.astype(np.uint8) * 255
            _, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            small = st[:, cv2.CC_STAT_AREA] < 40          # bỏ các đốm nhỏ
            m[small[lab]] = 0
            masks.append(m)
        return bev, masks[0], masks[1]

    def _find_base(self, mask, side):
        """Điểm bắt đầu (y, dải) của một vạch. side = +1: trái, -1: phải."""
        half, bh, win = LANE_WIDTH / 2, self.h // 10, 4
        for k in range(0, 6, 2):                           # từ gần ra xa
            v1 = self.h - k * bh
            hist = np.convolve((mask[v1 - win * bh:v1] > 0).sum(0).astype(float),
                               np.ones(9) / 9, "same")
            peaks = []
            while len(peaks) < 4 and hist.max() >= 3:
                u = int(hist.argmax())
                peaks.append(Y_HALF - u / BEV_SCALE)
                hist[max(0, u - 14):u + 15] = 0
            if self.prev is not None:                      # chỉ nhận vạch gần vị trí cũ
                a, b, c = self.prev
                x = X_FAR - (v1 - win * bh / 2) / BEV_SCALE
                y = a + b * x + c * x * x + side * half * np.sqrt(1 + (b + 2 * c * x) ** 2)
                peaks = sorted((q for q in peaks if abs(q - y) < 0.10), key=lambda q: abs(q - y))
            if peaks:
                return peaks[0], k
        return None

    def _track_line(self, mask, y_base, start=0, bands=10, half_win=0.055):
        """Cửa sổ trượt từ gần ra xa, bám theo độ dốc của vạch."""
        xs, ys = [], []
        bh = self.h // bands
        y, slope, miss = y_base, 0.0, 0
        for k in range(start, bands):
            v1 = self.h - k * bh
            band = mask[v1 - bh:v1]
            u = (Y_HALF - y) * BEV_SCALE
            u0, u1 = int(max(0, u - half_win * BEV_SCALE)), int(min(self.w, u + half_win * BEV_SCALE))
            if u1 <= u0:
                break
            vv, uu = np.nonzero(band[:, u0:u1])
            if len(uu) >= 6:
                yy = Y_HALF - (uu + u0) / BEV_SCALE
                xs.append(X_FAR - (vv + v1 - bh) / BEV_SCALE)
                ys.append(yy)
                new = float(yy.mean())
                if len(xs) > 1:
                    slope = 0.5 * slope + 0.5 * (new - y_last)
                y_last, y, miss = new, new + slope, 0
            else:
                miss += 1
                y += slope
                if miss >= 4:
                    break
        if not xs:
            return np.empty(0), np.empty(0)
        return np.concatenate(xs), np.concatenate(ys)

    def detect(self, img):
        """Trả về (coef | None, debug). coef = (a, b, c) của tâm lane."""
        bev, yellow, white = self.binarize(img)
        lines = []
        for mask, side in ((yellow, 1), (white, -1)):
            base = self._find_base(mask, side)
            lines.append(self._track_line(mask, *base) if base else (np.empty(0), np.empty(0)))
        lines = [l if len(l[0]) >= 40 else (np.empty(0), np.empty(0)) for l in lines]
        coef = self._fit(lines)
        if coef is None:
            self.misses += 1
            if self.misses > 10:   # mất lane > 0.5 s: quên và tìm lại từ đầu
                self.prev = None
        else:
            self.misses, self.prev = 0, coef
        return coef, dict(bev=bev, lines=lines)

    def _fit(self, lines):
        half = LANE_WIDTH / 2
        x = np.concatenate([l[0] for l in lines])
        if len(x) == 0:
            return None
        sign = np.concatenate([np.full(len(l[0]), s) for l, s in zip(lines, (-1.0, 1.0))])
        y = np.concatenate([l[1] for l in lines])
        deg = 2 if np.ptp(x) > 0.18 else 1
        slope = np.zeros_like(x)
        A = np.stack([x ** k for k in range(deg + 1)], 1)
        reg = np.diag([0, 1e-3, 4e-3][:deg + 1]) * len(x)
        for _ in range(3):         # dời mỗi vạch nửa bề rộng lane theo phương pháp tuyến
            t = y + sign * half * np.sqrt(1 + slope ** 2)
            p = np.linalg.solve(A.T @ A + reg, A.T @ t)
            slope = np.clip(p[1] + (2 * p[2] * x if deg == 2 else 0), -1.5, 1.5)
        return np.array([p[0], p[1], p[2] if deg == 2 else 0.0])


class OpenCVPIDController:
    name = "OpenCV + PID"

    def __init__(self, cfg: PIDConfig | None = None, camera: CameraModel | None = None,
                 dt=0.05, omega_max=4.0):
        self.cfg, self.dt, self.omega_max = cfg or PIDConfig(), dt, omega_max
        self.detector = LaneDetector(camera or CameraModel(), self.cfg.contrast)
        self.reset()

    def reset(self):
        self.detector.reset()
        self.integral = 0.0
        self.prev_e = None
        self.de = 0.0
        self.lost = 0
        self.last = (self.cfg.v_min, 0.0)
        self.debug = {}

    def act(self, img):
        c = self.cfg
        coef, dbg = self.detector.detect(img)
        self.debug = dict(dbg, coef=coef)
        if coef is None:
            # Mất lane: giữ lệnh cũ một lúc, sau đó đi chậm và quay về phía thấy lane lần cuối
            self.lost += 1
            if self.lost > 8:
                side = np.sign(self.prev_e) if self.prev_e else 1.0
                self.last = (0.06, 1.2 * side)
            else:
                self.last = (max(c.v_min, 0.95 * self.last[0]), 0.97 * self.last[1])
            return np.array(self.last, np.float32)
        x = c.lookahead
        e = float(coef[0] + coef[1] * x + coef[2] * x * x)      # > 0: tâm lane ở bên trái
        e = float(np.clip(e, -0.35, 0.35))
        if self.prev_e is None or self.lost > 8:
            self.de, self.integral = 0.0, 0.0
        else:
            self.de = 0.6 * self.de + 0.4 * (e - self.prev_e) / self.dt
        self.prev_e, self.lost = e, 0
        raw = c.kp * e + c.ki * self.integral + c.kd * self.de
        if abs(raw) < self.omega_max:                           # chống bão hoà tích phân
            self.integral = float(np.clip(self.integral + e * self.dt, -0.5, 0.5))
        w = float(np.clip(raw, -self.omega_max, self.omega_max))
        v = max(c.v_min, c.v_max - c.k_slow * abs(w))
        self.last = (v, w)
        return np.array(self.last, np.float32)

    def overlay(self, img, scale=5):
        """Vẽ kết quả nhận diện lên chính ảnh camera trước: vạch trái (đỏ),
        vạch phải (xanh), tâm lane (vàng), điểm nhìn trước (chấm xanh lá)."""
        out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        d = self.debug

        def to_img(x, y):
            p = self.detector.camera.ground_to_pixel @ np.stack([x, y, np.ones_like(x)])
            return np.round(((p[:2] / p[2]).T + 0.5) * scale).astype(np.int32)
        for (x, y), col in zip(d.get("lines", ()), ((80, 80, 255), (255, 170, 60))):
            for q in to_img(x, y) if len(x) else ():
                cv2.circle(out, tuple(map(int, q)), max(1, scale // 3), col, -1)
        if d.get("coef") is not None:
            f = d["coef"][::-1]
            x = np.linspace(X_NEAR, X_FAR, 30)
            cv2.polylines(out, [to_img(x, np.polyval(f, x))], False, (0, 230, 255), 3, cv2.LINE_AA)
            xl = np.array([self.cfg.lookahead])
            cv2.circle(out, tuple(map(int, to_img(xl, np.polyval(f, xl))[0])), 8, (0, 255, 0), -1, cv2.LINE_AA)
        return out
