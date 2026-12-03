"""Step 3. Cable geometry: how the lever arm and motor angle change with ankle angle. GUIDE.md section 3."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT, OUTPUTS
from exo.cable import cable_checks, make_cable
from exo.sector_cable import SectorCable, sector_checks
from exo.plotting import BLUE, INK, INK2, MUTED, RED, SURFACE, style_axes

P = DEFAULT
cab = make_cable(P)
SECTOR = isinstance(cab, SectorCable)
OUTPUTS.mkdir(parents=True, exist_ok=True)

print("Self-checks (all should be tiny):")
for k, val in (sector_checks(cab) if SECTOR else cable_checks(cab)).items():
    print(f"  {k:24s} {val:.3g}")

angles = (-15, 0, 15)
fig = plt.figure(figsize=(13, 7.5), dpi=130, facecolor=SURFACE)
gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])

for i, a_deg in enumerate(angles):
    ax = fig.add_subplot(gs[0, i])
    alpha = -np.radians(a_deg)
    phi = cab.phi_taut(alpha)
    ax.set_aspect("equal")
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    t = np.linspace(0, 2 * np.pi, 120)
    if SECTOR:
        ts = np.linspace(cab.crimp + alpha - 0.15, cab.beta + 0.35 + alpha, 80)
        ax.plot(cab.R * np.cos(ts), cab.R * np.sin(ts), color=INK2, lw=6, alpha=0.25, solid_capstyle="round")
        T1, T2 = cab.T_sector, cab.T_motor
    else:
        g = cab.path(alpha)
        ax.plot(g["H"][0] + cab.r1 * np.cos(t), g["H"][1] + cab.r1 * np.sin(t), color=INK2, lw=1.5)
        ax.plot(*g["H"], "o", color=INK2, ms=3)
        T1, T2 = g["T1"], g["T2"]
    ax.plot(cab.mc[0] + cab.r2 * np.cos(t), cab.mc[1] + cab.r2 * np.sin(t), color=INK2, lw=1.5)
    poly = cab.polyline(alpha, phi)
    ax.plot(poly[:, 0], poly[:, 1], color=RED, lw=2.4)
    ax.plot(*cab.mc, "o", color=INK2, ms=3)
    ax.plot(0, 0, "+", color=INK, ms=14, mew=2)
    ax.text(0.004, -0.012, "ankle axis", fontsize=8, color=INK)
    t_hat = (T2 - T1) / np.hypot(*(T2 - T1))
    foot_pt = T1 + t_hat * np.dot(-T1, t_hat)
    ax.plot([0, foot_pt[0]], [0, foot_pt[1]], color=BLUE, lw=2)
    ax.plot(*foot_pt, "o", color=BLUE, ms=4)
    mid = foot_pt / 2
    ax.text(mid[0] + 0.008, mid[1] + 0.009, f"{abs(cab.lever(alpha)) * 1000:.1f} mm", color=BLUE, fontsize=11, fontweight="semibold")
    ax.set_xlim(-0.03, 0.10)
    ax.set_ylim(-0.08, 0.11)
    ax.invert_xaxis()
    ax.set_title(f"ankle {a_deg:+d}°  ({'dorsiflexed' if a_deg > 0 else 'plantarflexed' if a_deg < 0 else 'neutral'})", fontsize=11,
                 fontweight="semibold", color=INK, loc="left")

ang = np.linspace(-20, 25, 181)
alphas = -np.radians(ang)
lever = np.array([cab.lever(a) for a in alphas]) * 1000
phi = np.degrees([cab.phi_taut(a) for a in alphas])

ax = fig.add_subplot(gs[1, 0])
style_axes(ax, "Lever arm", "mm")
ax.plot(ang, lever, color=BLUE, lw=2)
ax.set_xlabel("ankle angle, degrees (+ dorsiflexion)", fontsize=9, color=INK2)

ax = fig.add_subplot(gs[1, 1])
style_axes(ax, "Motor angle needed to keep the cable taut", "degrees")
ax.plot(ang, phi, color=INK, lw=2)
ax.set_xlabel("ankle angle, degrees (+ dorsiflexion)", fontsize=9, color=INK2)

ax = fig.add_subplot(gs[1, 2])
style_axes(ax, "Cable tension for a 18 N·m assist", "N")
ax.plot(ang, P.assist_peak_nm / (lever / 1000), color=RED, lw=2)
ax.set_xlabel("ankle angle, degrees (+ dorsiflexion)", fontsize=9, color=INK2)

fig.suptitle("Cable geometry, seen from the shank (heel to the left). Blue line = lever arm.", x=0.04, y=0.985, ha="left", fontsize=13,
             fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = OUTPUTS / "03_cable_geometry.png"
fig.savefig(out, facecolor=SURFACE)
print("saved", out)
