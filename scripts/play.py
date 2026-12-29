"""Xem trực tiếp, lái tay hoặc quay video.
    python -m scripts.play                              # xem PID chạy
    python -m scripts.play --mode manual                # lái bằng phím mũi tên
    python -m scripts.play --start recovery --difficulty hard --seed 10003
    python -m scripts.play --perturb shadow=3 missing=2
    python -m scripts.play --video results/demo.mp4     # quay video, không mở cửa sổ
Phím: N = map mới, R = chạy lại, ESC = thoát
"""
import argparse
import os

import cv2
import numpy as np

from controllers import OpenCVPIDController, PIDConfig
from lane_sim import LaneEnv

W, H = 800, 700


def frame(env, ctrl, cmd, title):
    """Chỉ góc nhìn camera trước (đúng ảnh bộ điều khiển nhận), kèm thông số. Ảnh BGR."""
    out = np.full((H, W, 3), 30, np.uint8)
    out[:600] = (ctrl.overlay(env.obs) if ctrl is not None and ctrl.debug
                 else cv2.resize(env.obs, (800, 600), interpolation=cv2.INTER_LINEAR))
    lines = [title, f"v = {cmd[0]:.2f} m/s   omega = {cmd[1]:+.2f} rad/s   "
             f"tien do {100 * env.progress / env.track.length:.0f}%   t = {env.t:.1f} s",
             f"(gia tri that) lech tam {100 * env.d:+.1f} cm   goc {np.degrees(env.psi):+.0f} do"]
    for i, s in enumerate(lines):
        cv2.putText(out, s, (14, 628 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pid", "manual"], default="pid")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    ap.add_argument("--start", choices=["center", "recovery"], default="center")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--perturb", nargs="*", default=[], metavar="LOAI=MUC")
    ap.add_argument("--config", default="controllers/pid_best.json")
    ap.add_argument("--video")
    a = ap.parse_args()
    pert = {k: int(v) for k, v in (p.split("=") for p in a.perturb)}
    env = LaneEnv(a.difficulty, pert, a.start)
    cfg = PIDConfig.load(a.config) if os.path.exists(a.config) else PIDConfig()
    ctrl = OpenCVPIDController(cfg) if a.mode == "pid" else None
    title = f"{a.mode.upper()} | {a.difficulty} | {a.start} | {' '.join(a.perturb) or 'duong sach'}"

    if a.video:
        if ctrl is None:
            ap.error("--video chỉ dùng với --mode pid")
        obs, info = env.reset(seed=a.seed)
        ctrl.reset()
        vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
        done = False
        while not done:
            cmd = ctrl.act(obs)
            vw.write(frame(env, ctrl, cmd, title))
            obs, _, te, tr, info = env.step(cmd)
            done = te or tr
        vw.release()
        print("Hoàn thành" if info["success"] else "Thất bại", "->", a.video)
        return

    import pygame
    pygame.init()
    screen, clock, seed = pygame.display.set_mode((W, H)), pygame.time.Clock(), a.seed
    pygame.display.set_caption("Lane sim")

    def restart():
        o, _ = env.reset(seed=seed)
        if ctrl:
            ctrl.reset()
        return o, False
    obs, done = restart()
    cmd, running = np.zeros(2), True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN and e.key in (pygame.K_n, pygame.K_r):
                seed += e.key == pygame.K_n
                obs, done = restart()
        if not done:
            if ctrl:
                cmd = ctrl.act(obs)
            else:
                k = pygame.key.get_pressed()
                cmd = np.array([0.35 * k[pygame.K_UP], 2.2 * (int(k[pygame.K_LEFT]) - int(k[pygame.K_RIGHT]))])
            obs, _, te, tr, info = env.step(cmd)
            done = te or tr
            state = title if not done else ("HOAN THANH" if info["success"] else "THAT BAI") + " - N: map moi, R: lai"
        img = frame(env, ctrl, cmd, state)
        screen.blit(pygame.surfarray.make_surface(img[..., ::-1].swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        clock.tick(20)
    pygame.quit()


if __name__ == "__main__":
    main()
