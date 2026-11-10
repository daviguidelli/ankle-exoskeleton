"""Step 9. Runs every subject in data/ at every speed and keeps the worst case. Add a subject by dropping its three files into data/."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from config import DATA, DEFAULT, OUTPUTS_ROOT
from exo.cable import Cable
from exo.dynamics import run_stride
from exo.gait import load_curves, load_summary
from exo.plotting import INK, INK2, RED, SURFACE, style_axes

P = DEFAULT
cab = Cable(P)
OUT = OUTPUTS_ROOT / "compare"
OUT.mkdir(parents=True, exist_ok=True)
DF_LIMIT_DEG = 15.0

subjects = sorted(p.name.split("_")[0] for p in DATA.glob("*_summary.csv"))
rows = []
for sid in subjects:
    curves = load_curves(DATA / f"{sid}_stride_curves.csv")
    summary = load_summary(DATA / f"{sid}_summary.csv")
    mass = json.load(open(DATA / f"{sid}_meta.json")).get("mass_kg")
    for v in sorted(summary):
        s = run_stride(cab, curves[v]["ankle_angle_l_mean"], summary[v]["stride_time_s"], summary[v]["fastest_pf_pct"], P)["summary"]
        rows.append(dict(subject=sid, mass_kg=mass, speed_mps=v, stride_s=summary[v]["stride_time_s"],
                         peak_dorsiflexion_deg=summary[v]["ankle_max_deg"], **s))

with open(OUT / "09_compare_subjects.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"{len(subjects)} subject(s): {', '.join(subjects)}\n")
print(f"{'subject':>8} {'kg':>5} {'max motor N·m':>14} {'min headroom rpm':>17} {'at m/s':>7} {'max bus A':>10} {'max DF deg':>11}")
for sid in subjects:
    r = [x for x in rows if x["subject"] == sid]
    worst = min(r, key=lambda x: x["min_headroom_rpm"])
    print(f"{sid:>8} {r[0]['mass_kg'] or 0:5.1f} {max(x['peak_motor_Nm'] for x in r):14.2f} {worst['min_headroom_rpm']:17.0f} "
          f"{worst['speed_mps']:7.2f} {max(x['peak_bus_A'] for x in r):10.2f} {max(x['peak_dorsiflexion_deg'] for x in r):11.1f}")

PANELS = [("peak_motor_Nm", "Peak motor torque", "N·m", max, P.peak_nm, f"{P.peak_nm:g} N·m rating"),
          ("min_headroom_rpm", "Min speed headroom", "rpm (below 0 = motor too slow)", min, 0, None),
          ("peak_bus_A", "Peak battery current", "A", max, P.bus_a_peak, f"{P.bus_a_peak:g} A driver peak"),
          ("peak_dorsiflexion_deg", "Peak dorsiflexion", "degrees", max, DF_LIMIT_DEG, f"+{DF_LIMIT_DEG:g}° design limit")]
speeds = sorted({r["speed_mps"] for r in rows})

fig, axs = plt.subplots(2, 2, figsize=(12, 7.6), dpi=130, facecolor=SURFACE)
for ax, (key, title, unit, pick, ref, ref_label) in zip(axs.ravel(), PANELS):
    style_axes(ax, title, unit)
    for sid in subjects:
        r = sorted((x for x in rows if x["subject"] == sid), key=lambda x: x["speed_mps"])
        ax.plot([x["speed_mps"] for x in r], [x[key] for x in r], color="#b9b7b1", lw=1.2)
    worst = [pick(x[key] for x in rows if x["speed_mps"] == v) for v in speeds]
    ax.plot(speeds, worst, color=INK, lw=2.4)
    ax.axhline(ref, color=RED if ref_label else "#cfcdc7", lw=1.2, ls=(0, (4, 3)) if ref_label else "-")
    if ref_label:
        ax.text(speeds[-1], ref, ref_label, ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xlabel("walking speed, m/s", fontsize=9, color=INK2)
handles = [plt.Line2D([], [], color="#b9b7b1", lw=1.2, label="each subject"), plt.Line2D([], [], color=INK, lw=2.4, label="worst case")]
fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, loc="upper right", ncol=2, bbox_to_anchor=(0.98, 0.995))
fig.suptitle(f"{len(subjects)} subject(s), {P.assist_peak_nm:g} N·m assist, {P.r_motor * 1000:g} mm pulleys, {P.spring_k / 1000:g} N/mm spring, {P.pack_v:g} V",
             x=0.04, y=0.985, ha="left", fontsize=13, fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = OUT / "09_compare_subjects.png"
fig.savefig(out, facecolor=SURFACE)
print("\nsaved", out, "and", OUT / "09_compare_subjects.csv")
