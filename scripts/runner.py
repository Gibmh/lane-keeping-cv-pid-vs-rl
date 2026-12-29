"""Chạy và chấm điểm một episode. Dùng chung cho PID lẫn RL sau này:
bộ điều khiển chỉ cần có reset() và act(ảnh) -> [v, omega]."""
import numpy as np

from lane_sim import LANE_WIDTH, LaneEnv

TRAIN_SEEDS = range(0, 1000)       # map để tune PID / train RL
TEST_SEED0 = 10_000                # map test, không được dùng khi tune / train


def run_episode(controller, seed, difficulty="medium", start="center", perturb=None):
    env = LaneEnv(difficulty, perturb, start)
    obs, info = env.reset(seed=seed)
    controller.reset()
    d, v, om = [info["d"]], [], []
    t_rec, hold = np.nan, 0
    while True:
        a = controller.act(obs)
        obs, _, term, trunc, info = env.step(a)
        d.append(info["d"]); v.append(info["v"]); om.append(float(a[1]))
        ok = abs(info["d"]) < 0.04 and abs(info["psi"]) < np.radians(10)
        hold = hold + 1 if ok else 0
        if hold == 10 and np.isnan(t_rec):          # giữ được 0.5 s mới tính là đã vào lane
            t_rec = info["t"] - 0.45
        if term or trunc:
            break
    d = np.abs(d)
    return dict(seed=seed, difficulty=difficulty, start=start,
                success=int(info["success"]), progress=info["progress"], time=info["t"],
                mean_abs_d_cm=100 * d.mean(), max_abs_d_cm=100 * d.max(),
                in_lane_pct=100 * (d <= LANE_WIDTH / 2).mean(), mean_speed=float(np.mean(v)),
                steer_jerk=float(np.abs(np.diff(om)).mean()), recovery_time=t_rec)
