"""Sinh đường khép kín ngẫu nhiên và vẽ bản đồ nhìn từ trên xuống.

Tâm đường: r(t) = R0 * (1 + sum a_k cos(k t + phi_k)). Dạng này luôn trơn, khép
kín và không tự cắt; độ khó được chọn theo bán kính cua nhỏ nhất.
"""
import cv2
import numpy as np

LANE_WIDTH = 0.30      # khoảng cách tâm 2 vạch [m]
LINE_WIDTH = 0.025     # bề rộng vạch [m]
PX_PER_M = 200
LINE_COLORS = ((60, 200, 235), (235, 235, 235))   # BGR: trái vàng, phải trắng
MARGIN = 0.8           # lề quanh đường [m]

# (bán kính cua nhỏ nhất: min, max) [m]
DIFFICULTY = {"easy": (0.80, 1.40), "medium": (0.50, 0.80), "hard": (0.30, 0.50)}


class Track:
    def __init__(self, seed=0, difficulty="medium"):
        self.seed, self.difficulty = int(seed), difficulty
        rng = np.random.default_rng([self.seed, list(DIFFICULTY).index(difficulty)])
        lo, hi = DIFFICULTY[difficulty]
        amp = {"easy": 0.10, "medium": 0.18, "hard": 0.25}[difficulty]
        t = np.linspace(0, 2 * np.pi, 4001)
        for _ in range(5000):
            r = np.ones_like(t)
            for k in range(2, 6):
                r += rng.uniform(-amp, amp) * np.cos(k * t + rng.uniform(0, 2 * np.pi)) * 2 / k
            r *= rng.uniform(1.4, 1.8)
            if r.min() < 0.6:
                continue
            pts = np.stack([r * np.cos(t), r * np.sin(t)], 1)
            self._resample(pts)
            if lo <= 1 / np.abs(self.curvature).max() <= hi and self._clear():
                break
        else:
            raise RuntimeError("Không sinh được đường phù hợp")
        if rng.random() < 0.5:                       # đổi chiều chạy
            self._resample(pts[::-1])
        self.origin = np.array([self.center[:, 0].min() - MARGIN,
                                self.center[:, 1].max() + MARGIN])
        size = np.ptp(self.center, axis=0) + 2 * MARGIN
        self.map_w, self.map_h = (size * PX_PER_M).astype(int)

    def _resample(self, pts):
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.length = s[-1]
        self.n = int(round(self.length / 0.01))      # 1 điểm mỗi ~1 cm
        self.ds = self.length / self.n
        q = np.arange(self.n) * self.ds
        self.center = np.stack([np.interp(q, s, pts[:, i]) for i in (0, 1)], 1)
        d = np.roll(self.center, -2, 0) - np.roll(self.center, 2, 0)
        self.heading = np.arctan2(d[:, 1], d[:, 0])
        dh = np.roll(self.heading, -3) - np.roll(self.heading, 3)
        dh = (dh + np.pi) % (2 * np.pi) - np.pi
        self.curvature = dh / (6 * self.ds)

    def _clear(self, min_gap=0.75):
        """Các đoạn đường không liền kề phải cách nhau đủ xa."""
        c = self.center[::8]
        n = len(c)
        dist = np.linalg.norm(c[:, None] - c[None], axis=2)
        i = np.arange(n)
        gap = np.abs(i[:, None] - i[None])
        gap = np.minimum(gap, n - gap) * 8 * self.ds
        return dist[gap > 1.3].min() > min_gap

    # ---------- hình học ----------
    def locate(self, x, y, hint=None, window=40):
        """Điểm gần nhất trên tâm đường -> (chỉ số, d). d > 0: xe lệch sang trái."""
        idx = (np.arange(self.n) if hint is None
               else np.arange(hint - window, hint + window + 1) % self.n)
        diff = np.array([x, y]) - self.center[idx]
        i = int(idx[np.argmin((diff ** 2).sum(1))])
        h = self.heading[i]
        dx, dy = x - self.center[i, 0], y - self.center[i, 1]
        return i, float(-np.sin(h) * dx + np.cos(h) * dy)

    def pose_at(self, i, d=0.0, psi=0.0):
        h = self.heading[i]
        return (self.center[i, 0] - np.sin(h) * d, self.center[i, 1] + np.cos(h) * d, h + psi)

    def robot_to_map(self, x, y, theta):
        """Ma trận 3x3: toạ độ xe (X, Y) [m] -> pixel bản đồ."""
        c, s, k = np.cos(theta), np.sin(theta), PX_PER_M
        return np.array([[k * c, -k * s, k * (x - self.origin[0])],
                         [-k * s, -k * c, k * (self.origin[1] - y)],
                         [0, 0, 1.0]])

    def to_px(self, pts):
        pts = np.asarray(pts, float)
        return np.stack([(pts[..., 0] - self.origin[0]) * PX_PER_M,
                         (self.origin[1] - pts[..., 1]) * PX_PER_M], -1)

    # ---------- vẽ ----------
    def render_map(self, perturb):
        """perturb: dict mức nhiễu 0..4 cho 'missing', 'clutter', 'shadow'."""
        rng = np.random.default_rng([self.seed, 77])
        W, H = self.map_w, self.map_h
        img = np.full((H, W, 3), 95, np.uint8)
        c = np.round(self.to_px(self.center) * 16).astype(np.int32)
        cv2.polylines(img, [c], True, (60, 60, 60),
                      int((LANE_WIDTH + 0.12) * PX_PER_M), cv2.LINE_AA, 4)
        tex = cv2.resize(rng.normal(0, 7, (H // 4 + 1, W // 4 + 1)).astype(np.float32), (W, H))
        img = np.clip(img + tex[..., None], 0, 255).astype(np.uint8)

        normal = np.stack([-np.sin(self.heading), np.cos(self.heading)], 1)
        lw = int(round(LINE_WIDTH * PX_PER_M))
        for j, side in enumerate((+1, -1)):
            keep = self._line_mask(perturb.get("missing", 0),
                                   np.random.default_rng([self.seed, 11 + j]))
            p = np.round(self.to_px(self.center + side * LANE_WIDTH / 2 * normal) * 16).astype(np.int32)
            q = np.roll(p, -1, 0)
            segs = np.stack([p, q], 1)[keep & np.roll(keep, -1)]
            cv2.polylines(img, list(segs), False, LINE_COLORS[j], lw, cv2.LINE_AA, 4)
        self._clutter(img, perturb.get("clutter", 0))
        return self._shadow(img, perturb.get("shadow", 0))

    def _line_mask(self, level, rng):
        """Xoá ngẫu nhiên các đoạn 0.3-0.8 m; mỗi vạch mất ~15% mỗi mức."""
        keep = np.ones(self.n, bool)
        while level and (~keep).mean() < 0.15 * level:
            a = rng.integers(self.n)
            keep[np.arange(a, a + int(rng.uniform(0.3, 0.8) / self.ds)) % self.n] = False
        return keep

    def _clutter(self, img, level):
        """Mảnh băng dính/vệt sơn trắng rơi trên mặt đường."""
        rng = np.random.default_rng([self.seed, 21])
        for _ in range(int(level * self.length * 0.6)):
            x, y, h = self.pose_at(rng.integers(self.n), rng.uniform(-0.22, 0.22))
            a, ln = rng.uniform(0, np.pi), rng.uniform(0.04, 0.16)
            e = 0.5 * ln * np.array([np.cos(a), np.sin(a)])
            p = np.round(self.to_px([[x - e[0], y - e[1]], [x + e[0], y + e[1]]])).astype(int)
            g = int(rng.uniform(170, 235))
            cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (g, g, g),
                     int(rng.integers(3, 7)), cv2.LINE_AA)

    def _shadow(self, img, level):
        """Bóng đổ mép sắc nằm cố định trên mặt đường."""
        if not level:
            return img
        rng = np.random.default_rng([self.seed, 31])
        mask = np.zeros(img.shape[:2], np.float32)
        for _ in range(int(level * self.length * 0.25)):
            x, y, _h = self.pose_at(rng.integers(self.n), rng.uniform(-0.2, 0.2))
            c = self.to_px([x, y])
            a = np.sort(rng.uniform(0, 2 * np.pi, 6))
            r = rng.uniform(0.12, 0.45, 6) * PX_PER_M
            poly = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1.0, cv2.LINE_AA)
        gain = 1 - np.clip(mask, 0, 1) * (0.45 + 0.1 * level)
        return (img * gain[..., None]).astype(np.uint8)
