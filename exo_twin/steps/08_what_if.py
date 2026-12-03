"""Step 8. Change one design parameter, see what it does at every speed. Edit PARAMETER and VALUES below."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from config import CURVES_CSV, DEFAULT, OUTPUTS, SPEEDS, SUMMARY_CSV
from exo.cable import make_cable
from exo.dynamics import run_stride
from exo.gait import load_curves, load_summary
from exo.plotting import BLUE_RAMP, INK, INK2, SURFACE, style_axes

PARAMETER = "spring_k"
VALUES = [1e9, 100e3, 50e3, 25e3, 15e3, 10e3, 5e3]
# Other things to try:
# PARAMETER, VALUES = "r_motor", [0.016, 0.021, 0.026, 0.031]
# PARAMETER, VALUES = "pack_v", [18.0, 22.2, 25.2]
# PARAMETER, VALUES = "assist_peak_nm", [14, 16, 18, 20]

curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
OUTPUTS.mkdir(parents=True, exist_ok=True)
METRICS = [("min_headroom_rpm", "Min speed headroom", "rpm (negative = too fast)"),
           ("peak_motor_Nm", "Peak motor torque", "N·m"),
           ("peak_bus_A", "Peak battery current", "A")]

results = {v: [] for v in SPEEDS}
print(f"{PARAMETER:>12} {'m/s':>5} {'headroom':>9} {'motor N·m':>10} {'bus A':>6} {'avg W':>6}")
for val in VALUES:
    P = replace(DEFAULT, **{PARAMETER: val})
    cab = make_cable(P)
    for v in SPEEDS:
        s = run_stride(cab, curves[v]["ankle_angle_l_mean"], summary[v]["stride_time_s"], summary[v]["fastest_pf_pct"], P)["summary"]
        results[v].append(s)
        print(f"{val:12g} {v:5.2f} {s['min_headroom_rpm']:9.0f} {s['peak_motor_Nm']:10.2f} {s['peak_bus_A']:6.2f} {s['avg_elec_W']:6.1f}")

fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), dpi=130, facecolor=SURFACE)
for ax, (key, title, unit) in zip(axs, METRICS):
    style_axes(ax, title, unit)
    if key == "min_headroom_rpm":
        ax.axhline(0, color="#cfcdc7", lw=1)
    for v, col in zip(SPEEDS, BLUE_RAMP):
        ax.plot(range(len(VALUES)), [s[key] for s in results[v]], "-o", color=col, lw=2, ms=4, label=f"{v:g} m/s")
    ax.set_xticks(range(len(VALUES)))
    ax.set_xticklabels([f"{x:g}" for x in VALUES], fontsize=8)
    ax.set_xlabel(PARAMETER, fontsize=9, color=INK2)
axs[0].legend(frameon=False, fontsize=9, labelcolor=INK2)
fig.suptitle(f"What if {PARAMETER} changes", x=0.04, y=0.98, ha="left", fontsize=13, fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
out = OUTPUTS / f"08_what_if_{PARAMETER}.png"
fig.savefig(out, facecolor=SURFACE)
print("saved", out)
