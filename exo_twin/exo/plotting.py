"""Matplotlib helpers shared by the step scripts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from config import ASSETS, SUBJECT

for name in ("Regular", "Medium", "SemiBold"):
    fm.fontManager.addfont(str(ASSETS / "fonts" / f"Inter-{name}.otf"))
plt.rcParams["font.family"] = "Inter"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#ebeae6"
RED, BLUE = "#d63027", "#2a78d6"
BLUE_RAMP = ("#86b6ee", "#2a78d6", "#123f7a")


def style_axes(ax, title=None, unit=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cfcdc7")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    if title:
        ax.set_title(f"{title}  ·  {unit}" if unit else title, loc="left", fontsize=11, fontweight="semibold", color=INK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)


def line_panel(ax, x, y, color, title, unit, ref=None, ref_label=None, zero=False, fill=False, ylim=None, avg=None):
    style_axes(ax, title, unit)
    if zero:
        ax.axhline(0, color="#cfcdc7", lw=1)
    if fill:
        ax.fill_between(x, 0, y, color=color, alpha=0.14, lw=0)
    ax.plot(x, y, color=color, lw=2, solid_capstyle="round")
    if ref is not None:
        ax.axhline(ref, color=INK2, lw=1.2, ls=(0, (4, 3)))
        ax.text(99, ref, ref_label, ha="right", va="bottom", fontsize=9, color=INK2)
    if avg is not None:
        ax.axhline(avg[0], color=MUTED, lw=1, ls=(0, (2, 3)))
        ax.text(99, avg[0], avg[1], ha="right", va="bottom", fontsize=9, color=INK2)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, 100)


def six_panel(d, v, P, path):
    s = d["summary"]
    x = d["p"] * 100
    fig, axs = plt.subplots(2, 3, figsize=(12.8, 7.2), dpi=150, facecolor=SURFACE)
    ax = axs.ravel()
    line_panel(ax[0], x, d["ankle_deg"], INK, "Ankle angle", "degrees (− plantarflexion)", zero=True)
    line_panel(ax[1], x, d["tau_a"], RED, "Assist torque at the ankle", "N·m", fill=True, ylim=(0, max(P.assist_peak_nm * 1.2, 1)))
    line_panel(ax[2], x, d["rpm"], BLUE, "Motor speed", "rpm", zero=True)
    ax[2].plot(x, d["rpm_lim"], color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax[2].text(2, d["rpm_lim"].max(), "speed limit at this torque", ha="left", va="bottom", fontsize=9, color=INK2)
    ax[2].set_ylim(min(d["rpm"].min() - 15, -20), max(d["rpm_lim"].max(), d["rpm"].max()) + 30)
    line_panel(ax[3], x, d["tau_m"], INK, "Motor torque", "N·m", ref=P.peak_nm, ref_label=f"{P.peak_nm:g} N·m peak rating",
               ylim=(0, 8.5), fill=True)
    line_panel(ax[4], x, d["p_elec"], INK, "Electrical power", "W", ylim=(0, max(100, d["p_elec"].max() * 1.15)),
               avg=(s["avg_elec_W"], f"average {s['avg_elec_W']:.1f} W"))
    line_panel(ax[5], x, d["cur"], INK, "Battery current", f"A at {P.pack_v:g} V", ref=P.bus_a_peak,
               ref_label=f"{P.bus_a_peak:g} A driver peak", ylim=(0, max(6, d["cur"].max() * 1.1)))
    for a in ax[3:]:
        a.set_xlabel("% of stride", fontsize=9, color=INK2)
    for a in ax[:3]:
        a.set_xticklabels([])
    fig.suptitle(f"{v:.2f} m/s walking  ·  stride {d['stride_s']:.2f} s  ·  design simulation, not measured performance",
                 x=0.04, y=0.985, ha="left", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.04, 0.925, f"Subject {SUBJECT} gait (Camargo et al. 2021). " + (f"{P.assist_pct:g}% of peak plantarflexion moment ({P.assist_peak_nm:.1f} N·m)" if P.assist_pct is not None else f"{P.assist_peak_nm:g} N·m") + " assist, " + f"{P.r_motor * 1000:.0f} mm motor pulley, "
             f"{P.spring_k / 1000:g} N/mm series spring, {P.pack_v:g} V pack.", fontsize=9.5, color=INK2, ha="left")
    fig.tight_layout(rect=(0.02, 0.0, 0.99, 0.91), h_pad=2.2, w_pad=2.4)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
