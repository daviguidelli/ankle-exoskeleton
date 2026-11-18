"""Subject-specific assist: a percentage of the subject's own peak plantarflexion moment at each speed.
Start at ASSIST_PCT_MAX and step down until motor torque, battery current and motor speed all fit."""
from dataclasses import replace

import numpy as np

from config import ASSIST_PCT_MAX, ASSIST_PCT_MIN, ASSIST_PCT_STEP, DEFAULT
from exo.dynamics import run_stride


def limits_failed(s, P):
    out = []
    if s["peak_motor_Nm"] > P.peak_nm:
        out.append("torque")
    if s["peak_bus_A"] > P.bus_a_peak:
        out.append("current")
    if s["min_headroom_rpm"] < 0:
        out.append("speed")
    return out


def fit_assist(cab, curve, summ, P=DEFAULT):
    """Returns (params with the chosen assist, dynamics result, what stopped 15%)."""
    ref = summ["peak_pf_moment_Nm"]
    first_block = None
    for pct in np.arange(ASSIST_PCT_MAX, ASSIST_PCT_MIN - 1e-9, -ASSIST_PCT_STEP):
        Pp = replace(P, assist_pct=float(pct), assist_peak_nm=float(pct / 100 * ref))
        d = run_stride(cab, curve["ankle_angle_l_mean"], summ["stride_time_s"], summ["fastest_pf_pct"], Pp)
        fails = limits_failed(d["summary"], Pp)
        if not fails:
            return Pp, d, first_block or "none"
        first_block = first_block or "+".join(fails)
    Pp = replace(P, assist_pct=0.0, assist_peak_nm=0.0)
    d = run_stride(cab, curve["ankle_angle_l_mean"], summ["stride_time_s"], summ["fastest_pf_pct"], Pp)
    return Pp, d, (first_block or "") + " (no feasible assist)"
