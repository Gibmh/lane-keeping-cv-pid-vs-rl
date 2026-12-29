"""Camera pinhole gắn trước xe, nhìn chếch xuống mặt đường phẳng.

Hệ toạ độ xe: X hướng tới trước, Y sang trái, gốc ở giữa trục 2 bánh [m].
"""
import cv2
import numpy as np


class CameraModel:
    def __init__(self, width=160, height=120, hfov_deg=100.0,
                 cam_height=0.15, pitch_deg=35.0, cam_x=0.05, max_dist=2.5):
        self.width, self.height = width, height
        f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
        cu, cv = (width - 1) / 2, (height - 1) / 2
        s, c, h = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg)), cam_height
        # a = (u-cu)/f, b = (v-cv)/f;  w = s + c*b  (w > 0: tia chạm mặt đất)
        w = np.array([0, c / f, s - c * cv / f])
        dx = np.array([0, -s / f, c + s * cv / f])
        y = np.array([-h / f, 0, h * cu / f])
        self.pixel_to_ground = np.stack([cam_x * w + h * dx, y, w])
        self.ground_to_pixel = np.linalg.inv(self.pixel_to_ground)
        rows = w[1] * np.arange(height) + w[2]
        self.sky_rows = rows < h / max_dist

    def project(self, X, Y):
        p = self.ground_to_pixel @ np.array([X, Y, 1.0])
        return p[:2] / p[2]

    def render(self, map_img, robot_to_map):
        """Chiếu ảnh bản đồ (nhìn từ trên) sang góc nhìn camera."""
        H = robot_to_map @ self.pixel_to_ground
        img = cv2.warpPerspective(
            map_img, H, (self.width, self.height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(95, 95, 95))
        img[self.sky_rows] = (170, 160, 150)
        return img
