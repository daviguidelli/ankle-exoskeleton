"""Step 2. The measured human gait (subject AB06) at three speeds. GUIDE.md section 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from config import CURVES_CSV, OUTPUTS, SPEEDS, SUBJECT, SUMMARY_CSV
from exo.gait import load_curves, load_summary
from exo.plotting import BLUE_RAMP, INK, INK2, SURFACE, style_axes

curves = load_curves(CURVES_CSV)
summary = load_summary(SUMMARY_CSV)
OUTPUTS.mkdir(parents=True, exist_ok=True)

print(f"{'speed':>6} {'stride s':>9} {'peak PF moment':>15} {'peak power':>11} {'peak DF':>8} {'peak PF':>8}")
for v in SPEEDS:
    s = summary[v]
    print(f"{v:6.2f} {s['stride_time_s']:9.3f} {s['peak_pf_moment_Nm']:12.0f} N·m {s['peak_ankle_power_W']:8.0f} W "
          f"{s['ankle_max_deg']:+7.1f}° {s['ankle_min_deg']:+7.1f}°")

panels = [("ankle_angle_l_mean", "Ankle angle", "degrees (− plantarflexion)"),
          ("ankle_angle_l_moment_mean", "Ankle moment", "N·m (− plantarflexion)"),
          ("ankle_angle_l_power_mean", "Ankle power", "W"),
          ("knee_angle_l_mean", "Knee angle", "degrees (− flexion)")]
fig, axs = plt.subplots(2, 2, figsize=(11, 7), dpi=130, facecolor=SURFACE)
for ax, (key, title, unit) in zip(axs.ravel(), panels):
    style_axes(ax, title, unit)
    ax.axhline(0, color="#cfcdc7", lw=1)
    for v, col in zip(SPEEDS, BLUE_RAMP):
        y = curves[v][key]
        ax.plot(curves[v]["pct"], y, color=col, lw=2, label=f"{v:g} m/s")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of stride (0 = heel strike)", fontsize=9, color=INK2)
axs[0, 0].legend(frameon=False, fontsize=9, labelcolor=INK2)
fig.suptitle(f"Subject {SUBJECT}, mean over strides", x=0.04, y=0.98, ha="left", fontsize=13, fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = OUTPUTS / "02_gait.png"
fig.savefig(out, facecolor=SURFACE)
print("saved", out)
