"""Assist torque to cable tension to motor speed, torque, power and battery current. GUIDE.md sections 3 and 4."""
import numpy as np

from config import DEFAULT


def periodic(y):
    n = len(y) - 1
    ramp = np.linspace(0, 1, n + 1)
    return (y - (y[-1] - y[0]) * ramp)[:-1]


def assist_torque(p, fastest_pf_pct, P=DEFAULT):
    centre = (fastest_pf_pct / 100.0 - P.assist_lead) % 1.0
    dp = (p - centre + 0.5) % 1.0 - 0.5
    return P.assist_peak_nm * np.exp(-0.5 * (dp / P.assist_sigma) ** 2)


def motor_limit_rpm(tau, P=DEFAULT):
    return np.maximum(P.noload_rpm_24v * P.pack_v / 24.0 - P.droop_rpm_per_nm * np.abs(tau), 0.0)


def run_stride(cab, ankle_deg, stride_s, fastest_pf_pct, P=DEFAULT):
    a_deg = periodic(np.asarray(ankle_deg, float))
    n = len(a_deg)
    dt = stride_s / n
    alpha = -np.radians(a_deg)
    p = np.arange(n) / n

    tau_ankle = assist_torque(p, fastest_pf_pct, P)
    lever = np.array([cab.lever(x) for x in alpha])
    phi_cable = np.array([cab.phi_taut(x) for x in alpha])

    tension = np.maximum(tau_ankle / lever, P.pretension_nm / cab.r2)
    tau_m = tension * cab.r2
    phi_m = phi_cable + tension / P.spring_k / cab.r2

    omega = (np.roll(phi_m, -1) - np.roll(phi_m, 1)) / (2 * dt)
    rpm = omega * 60 / (2 * np.pi)
    rpm_lim = motor_limit_rpm(tau_m, P)

    p_mech = tau_m * omega
    p_elec = np.maximum(p_mech, 0) + P.loss_b * tau_m ** 2 + P.loss_c * np.abs(omega) + P.electronics_w
    cur = p_elec / P.pack_v
    tau_delivered = tension * lever

    out = dict(t=np.arange(n) * dt, p=p, ankle_deg=a_deg, alpha=alpha, lever=lever, phi_c=phi_cable, phi_m=phi_m,
               tension=tension, tau_m=tau_m, tau_a=tau_delivered, rpm=rpm, rpm_lim=rpm_lim, p_mech=p_mech,
               p_elec=p_elec, cur=cur, dt=dt, stride_s=stride_s)
    loaded = tau_m > 1.0
    out["summary"] = dict(
        peak_tension_N=float(tension.max()),
        peak_motor_Nm=float(tau_m.max()),
        rms_motor_Nm=float(np.sqrt(np.mean(tau_m ** 2))),
        peak_rpm=float(np.abs(rpm).max()),
        min_headroom_rpm=float((rpm_lim - np.abs(rpm))[loaded if loaded.any() else slice(None)].min()),
        over_speed_frac=float(np.mean((np.abs(rpm) > rpm_lim) & loaded)),
        avg_elec_W=float(p_elec.mean()),
        peak_elec_W=float(p_elec.max()),
        peak_bus_A=float(cur.max()),
        energy_4h_Wh=float(p_elec.mean() * 4),
        peak_assist_Nm=float(tau_delivered.max()),
        lever_min_mm=float(lever.min() * 1e3),
        lever_max_mm=float(lever.max() * 1e3),
        spring_stretch_peak_mm=float((tension / P.spring_k).max() * 1e3))
    return out
