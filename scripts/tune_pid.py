"""Tune PID bằng tìm kiếm ngẫu nhiên, CHỈ trên map train.
    python -m scripts.tune_pid --trials 60
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import cv2
import numpy as np

from controllers import OpenCVPIDController, PIDConfig
from .runner import run_episode

# Bộ tình huống tune: đường sạch, xuất phát lệch và nhiễu nhẹ (mức 2)
CASES = ([(s, diff, "center", None) for diff in ("easy", "medium", "hard") for s in (0, 1)]
         + [(s, diff, "recovery", None) for diff in ("easy", "medium", "hard") for s in (2, 3)]
         + [(s, "medium", "center", {k: 2}) for k in
            ("light", "shadow", "noise", "missing", "clutter") for s in (4, 5)])


def sample(rng):
    return PIDConfig(kp=float(rng.uniform(5, 22)), ki=float(rng.uniform(0, 2)),
                     kd=float(rng.uniform(0, 1.8)), lookahead=float(rng.uniform(0.15, 0.34)),
                     v_max=float(rng.uniform(0.30, 0.50)), v_min=0.12,
                     k_slow=float(rng.uniform(0.02, 0.16)), contrast=float(rng.uniform(0.35, 1.1)))


def score(cfg):
    cv2.setNumThreads(1)
    ctrl, total, wins = OpenCVPIDController(cfg), 0.0, 0
    for seed, diff, start, pert in CASES:
        r = run_episode(ctrl, seed, diff, start, pert)
        wins += r["success"]
        total += (100 * r["success"] + 20 * min(r["progress"], 1) - 4 * r["mean_abs_d_cm"]
                  + 60 * r["mean_speed"] - 5 * r["steer_jerk"])
    return total / len(CASES), wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="controllers/pid_best.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cfgs = [PIDConfig()] + [sample(rng) for _ in range(a.trials - 1)]
    best = (-np.inf, None)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (cfg, (sc, wins)) in enumerate(zip(cfgs, ex.map(score, cfgs))):
            if sc > best[0]:
                best = (sc, cfg)
                cfg.save(a.out)
                print(f"[{i + 1}/{len(cfgs)}] điểm {sc:.1f}, hoàn thành {wins}/{len(CASES)}: "
                      + ", ".join(f"{k}={v:.3g}" for k, v in asdict(cfg).items()), flush=True)
    print("Đã lưu cấu hình tốt nhất vào", a.out)


if __name__ == "__main__":
    main()
