"""Đánh giá OpenCV + PID trên map test (seed >= 10000).
    python -m scripts.evaluate --maps 50
Kết quả: results/pid_episodes.csv, results/pid_summary.csv và 2 biểu đồ PNG.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controllers import OpenCVPIDController, PIDConfig
from lane_sim import PERTURBATIONS
from .runner import TEST_SEED0, run_episode

CONFIG = "controllers/pid_best.json"
VI = dict(easy="Dễ", medium="Vừa", hard="Khó", light="Tối + chói", shadow="Bóng đổ",
          noise="Nhiễu + mờ", missing="Mất vạch", clutter="Vệt trắng lạ")
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def job(args):
    cv2.setNumThreads(1)
    exp, kind, level, seed, diff, start = args
    cfg = PIDConfig.load(CONFIG) if os.path.exists(CONFIG) else PIDConfig()
    r = run_episode(OpenCVPIDController(cfg), seed, diff, start, {kind: level} if kind else None)
    return dict(experiment=exp, perturbation=kind or "none", level=level, **r)


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    mid, h = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - h), 100 * (mid + h)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["experiment"], r["difficulty"], r["start"],
                           r["perturbation"], r["level"]), []).append(r)
    out = []
    for key, g in groups.items():
        k = sum(r["success"] for r in g)
        lo, hi = wilson(k, len(g))
        rec = [r["recovery_time"] for r in g if not np.isnan(r["recovery_time"])]
        s = dict(zip(("experiment", "difficulty", "start", "perturbation", "level"), key))
        s.update(n=len(g), success_pct=100 * k / len(g), ci_low=lo, ci_high=hi)
        for m in ("mean_abs_d_cm", "in_lane_pct", "mean_speed", "steer_jerk"):
            s[m] = float(np.mean([r[m] for r in g]))
        s["median_recovery_s"] = float(np.median(rec)) if rec else float("nan")
        out.append(s)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_nominal(summ, path):
    s = {(r["difficulty"], r["start"]): r for r in summ if r["experiment"] == "nominal"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m, title, fmt in ((axes[0], "success_pct", "Tỉ lệ hoàn thành 1 vòng (%)", "{:.0f}"),
                              (axes[1], "mean_abs_d_cm", "Sai số lệch tâm trung bình (cm)", "{:.1f}")):
        for j, (st, lab, col) in enumerate((("center", "Xuất phát trong lane", BLUE),
                                            ("recovery", "Xuất phát lệch", ORANGE))):
            for i, d in enumerate(("easy", "medium", "hard")):
                y, x = s[d, st][m], i + (j - 0.5) * 0.34
                ax.bar(x, y, 0.32, color=col, label=lab if i == 0 else None)
                ax.text(x, y, fmt.format(y), ha="center", va="bottom", color=INK, fontsize=9)
        ax.set_xticks(range(3), [VI[d] for d in ("easy", "medium", "hard")])
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        style(ax)
    axes[0].set_ylim(0, 112)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


def plot_sweep(summ, path):
    base = next(r for r in summ if r["experiment"] == "robustness" and r["level"] == 0)
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.4), sharey=True)
    for ax, kind in zip(axes, PERTURBATIONS):
        g = [base] + sorted((r for r in summ if r["perturbation"] == kind), key=lambda r: r["level"])
        x = [r["level"] for r in g]
        ax.fill_between(x, [r["ci_low"] for r in g], [r["ci_high"] for r in g], color=BLUE, alpha=.15, lw=0)
        ax.plot(x, [r["success_pct"] for r in g], "o-", color=BLUE, lw=2, ms=6)
        ax.annotate(f"{g[-1]['success_pct']:.0f}%", (4, g[-1]["success_pct"]),
                    xytext=(0, 9 if g[-1]["success_pct"] > 90 else -18),
                    textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_title(VI[kind], loc="left", color=INK, fontsize=11)
        ax.set_xticks(range(5))
        ax.set_xlabel("Mức nhiễu", color=MUTED)
        ax.set_ylim(-8, 112)
        style(ax)
    axes[0].set_ylabel("Hoàn thành 1 vòng (%)", color=MUTED)
    fig.suptitle(f"OpenCV + PID khi điều kiện xấu dần (đường vừa, {base['n']:.0f} map test mỗi điểm, "
                 "dải mờ: khoảng tin cậy 95%)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    seeds = range(TEST_SEED0, TEST_SEED0 + a.maps)
    jobs = [("nominal", None, 0, s, d, st) for d in ("easy", "medium", "hard")
            for st in ("center", "recovery") for s in seeds]
    jobs += [("robustness", None, 0, s, "medium", "center") for s in seeds]
    jobs += [("robustness", k, lv, s, "medium", "center")
             for k in PERTURBATIONS for lv in range(1, 5) for s in seeds]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} episode", flush=True)
    summ = summarize(rows)
    os.makedirs(a.out, exist_ok=True)
    write_csv(f"{a.out}/pid_episodes.csv", rows)
    write_csv(f"{a.out}/pid_summary.csv", summ)
    plot_nominal(summ, f"{a.out}/pid_nominal.png")
    plot_sweep(summ, f"{a.out}/pid_robustness.png")
    for r in summ:
        print(f"{r['experiment']:<11}{r['difficulty']:<8}{r['start']:<10}{r['perturbation']:<9}"
              f"{r['level']}  hoàn thành {r['success_pct']:5.1f}%  |d| {r['mean_abs_d_cm']:5.2f} cm  "
              f"v {r['mean_speed']:.2f} m/s  vào lane {r['median_recovery_s']:.2f} s")


if __name__ == "__main__":
    main()
