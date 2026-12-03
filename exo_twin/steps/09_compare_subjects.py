"""Step 9. Every subject in data/ at every speed, with the subject-specific assist rule from config.py.
Writes outputs/compare/09_compare_subjects.csv (every subject x speed), 09_per_subject.csv (one line each) and a figure.
Add a subject by dropping its three files into data/."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt

from config import ASSIST_PCT_MAX, DATA, DEFAULT, GEOMETRY, OUTPUTS_ROOT
from exo.assist import fit_assist
from exo.cable import make_cable
from exo.gait import load_curves, load_summary
from exo.plotting import INK, INK2, RED, SURFACE, style_axes

P = DEFAULT
cab = make_cable(P)
OUT = OUTPUTS_ROOT / "compare"
OUT.mkdir(parents=True, exist_ok=True)
DF_LIMIT_DEG = 15.0
COLORS = ["#2a6fdb", "#e0731b", "#1f9e6e", "#c43d6a", "#7a4fd1", "#a6761d", "#2b2d33", "#5aa9c9"]

subjects = sorted(p.name.split("_")[0] for p in DATA.glob("*_summary.csv"))
rows = []
for sid in subjects:
    curves = load_curves(DATA / f"{sid}_stride_curves.csv")
    summary = load_summary(DATA / f"{sid}_summary.csv")
    mass = json.load(open(DATA / f"{sid}_meta.json")).get("mass_kg")
    for v in sorted(summary):
        Pv, d, limit = fit_assist(cab, curves[v], summary[v], P)
        rows.append(dict(subject=sid, mass_kg=round(mass, 1), speed_mps=v, stride_s=summary[v]["stride_time_s"],
                         peak_pf_moment_Nm=summary[v]["peak_pf_moment_Nm"], assist_pct=Pv.assist_pct,
                         assist_Nm=round(Pv.assist_peak_nm, 2), limited_by=limit,
                         peak_dorsiflexion_deg=summary[v]["ankle_max_deg"], **d["summary"]))

with open(OUT / "09_compare_subjects.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

per = []
for sid in subjects:
    r = [x for x in rows if x["subject"] == sid]
    per.append(dict(subject=sid, mass_kg=r[0]["mass_kg"], speeds=len(r),
                    speed_range=f"{r[0]['speed_mps']:.2f}-{r[-1]['speed_mps']:.2f}",
                    assist_pct_min=min(x["assist_pct"] for x in r), assist_pct_max=max(x["assist_pct"] for x in r),
                    assist_Nm_min=min(x["assist_Nm"] for x in r), assist_Nm_max=max(x["assist_Nm"] for x in r),
                    speeds_at_full_pct=sum(x["assist_pct"] >= ASSIST_PCT_MAX for x in r),
                    main_limit=max({x["limited_by"] for x in r}, key=lambda k: sum(x["limited_by"] == k for x in r)),
                    max_motor_Nm=round(max(x["peak_motor_Nm"] for x in r), 2),
                    min_headroom_rpm=round(min(x["min_headroom_rpm"] for x in r), 0),
                    max_bus_A=round(max(x["peak_bus_A"] for x in r), 2),
                    max_avg_W=round(max(x["avg_elec_W"] for x in r), 1),
                    max_dorsiflexion_deg=round(max(x["peak_dorsiflexion_deg"] for x in r), 1)))
with open(OUT / "09_per_subject.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per[0]))
    w.writeheader()
    w.writerows(per)

print(f"{len(subjects)} subjects, geometry from '{GEOMETRY['source']}', start at {ASSIST_PCT_MAX:g}% and step down\n")
print(f"{'subject':>7} {'kg':>5} {'assist %':>9} {'assist N·m':>11} {'at 15%':>7} {'blocks 15%':>22} {'motor N·m':>9} {'headroom':>9} {'bus A':>6} {'max DF':>7}")
for q in per:
    print(f"{q['subject']:>7} {q['mass_kg']:5.1f} {q['assist_pct_min']:4.0f}-{q['assist_pct_max']:<4.0f} {q['assist_Nm_min']:5.1f}-{q['assist_Nm_max']:<5.1f} "
          f"{q['speeds_at_full_pct']:3d}/{q['speeds']:<3d} {q['main_limit']:>22} {q['max_motor_Nm']:9.2f} {q['min_headroom_rpm']:9.0f} "
          f"{q['max_bus_A']:6.2f} {q['max_dorsiflexion_deg']:6.1f}°")

PANELS = [("assist_pct", "Assist the motor can give", "% of own peak PF moment", ASSIST_PCT_MAX, f"{ASSIST_PCT_MAX:g}% target"),
          ("assist_Nm", "Assist torque at the ankle", "N·m", None, None),
          ("peak_motor_Nm", "Peak motor torque", "N·m", P.peak_nm, f"{P.peak_nm:g} N·m rating"),
          ("min_headroom_rpm", "Min motor speed headroom", "rpm (below 0 = motor too slow)", 0, "0 rpm"),
          ("peak_bus_A", "Peak battery current", f"A at {P.pack_v:g} V", P.bus_a_peak, f"{P.bus_a_peak:g} A driver peak"),
          ("peak_dorsiflexion_deg", "Peak dorsiflexion (gait data)", "degrees", DF_LIMIT_DEG, f"+{DF_LIMIT_DEG:g}° design limit")]

fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), dpi=130, facecolor=SURFACE)
for ax, (key, title, unit, ref, ref_label) in zip(axs.ravel(), PANELS):
    style_axes(ax, title, unit)
    for i, sid in enumerate(subjects):
        r = [x for x in rows if x["subject"] == sid]
        ax.plot([x["speed_mps"] for x in r], [x[key] for x in r], color=COLORS[i % len(COLORS)], lw=1.8)
    if ref is not None:
        ax.axhline(ref, color=RED, lw=1.2, ls=(0, (4, 3)))
        ax.text(0.99, ref, ref_label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xlabel("walking speed, m/s", fontsize=9, color=INK2)
handles = [plt.Line2D([], [], color=COLORS[i % len(COLORS)], lw=2.4, label=f"{s} ({per[i]['mass_kg']:.0f} kg)") for i, s in enumerate(subjects)]
fig.legend(handles=handles, frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right", ncol=len(subjects), bbox_to_anchor=(0.99, 0.94))
fig.suptitle(f"{len(subjects)} subjects, assist = {ASSIST_PCT_MAX:g}% of each subject's peak plantarflexion moment, lowered until the motor fits  ·  "
             f"{GEOMETRY['source']}, {P.r_motor * 1000:.0f} mm motor pulley, {P.pack_v:g} V",
             x=0.02, y=0.985, ha="left", fontsize=12.5, fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
out = OUT / "09_compare_subjects.png"
fig.savefig(out, facecolor=SURFACE)
print("\nsaved", out, OUT / "09_compare_subjects.csv", OUT / "09_per_subject.csv")
