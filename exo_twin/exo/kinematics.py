"""Leg pose over one stride, with the foot kept on the treadmill belt. GUIDE.md section 7."""
import json

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from config import ASSETS, FOLLOW, L_SHANK, L_THIGH

TOE_OFF_MOMENT_NM = 8.0


def periodic_spline(y):
    n = len(y) - 1
    x = np.arange(n + 1) / n
    yy = y.copy()
    yy[-1] = yy[0]
    return CubicSpline(x, yy, bc_type="periodic")


def toe_off_fraction(moment, peak_idx):
    n = len(moment) - 1
    i = int(peak_idx)
    while i < n and abs(moment[i]) > TOE_OFF_MOMENT_NM:
        i += 1
    return i / n


def load_sole(bin_m=0.004):
    man = json.load(open(ASSETS / "manifest.json"))
    foot = [p for p in man if "5_2Foot" in p["name"]][0]
    v = np.asarray(trimesh.load(ASSETS / "mesh" / foot["file"]).vertices)
    edges = np.arange(v[:, 0].min(), v[:, 0].max() + bin_m, bin_m)
    pts = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = v[(v[:, 0] >= a) & (v[:, 0] < b)]
        if len(sel):
            j = np.argmin(sel[:, 1])
            pts.append((sel[j, 0], sel[j, 1]))
    return np.array(pts)


def foot_points_world(sole, ankle_xy, psi_f):
    c, s = np.cos(psi_f), np.sin(psi_f)
    lx, ly = -sole[:, 0], sole[:, 1]
    return np.stack([ankle_xy[0] + c * lx - s * ly, ankle_xy[1] + s * lx + c * ly], axis=1)


def chain(tilt, hip, knee, ankle, hip_xy):
    psi_t = np.radians(tilt + hip)
    psi_s = psi_t + np.radians(knee)
    psi_f = psi_s + np.radians(ankle)
    knee_xy = hip_xy + L_THIGH * np.array([np.sin(psi_t), -np.cos(psi_t)])
    ankle_xy = knee_xy + L_SHANK * np.array([np.sin(psi_s), -np.cos(psi_s)])
    return psi_t, psi_s, psi_f, knee_xy, ankle_xy


def build_cycle(cur, v, stride_s, sole, n=200, follow=FOLLOW):
    p = np.arange(n) / n
    f = lambda k: periodic_spline(cur[k])(p)
    tilt, pelvis_ty, hip, knee, ankle = (f("pelvis_tilt_mean"), f("pelvis_ty_mean"), f("hip_flexion_l_mean"),
                                         f("knee_angle_l_mean"), f("ankle_angle_l_mean"))
    moment = cur["ankle_angle_l_moment_mean"]
    p_to = toe_off_fraction(moment, np.argmin(moment))

    rel_y = np.zeros(n)
    lowest = np.zeros(n, int)
    xrel = np.zeros((n, len(sole)))
    for i in range(n):
        _, _, psi_f, _, ank_xy = chain(tilt[i], hip[i], knee[i], ankle[i], np.zeros(2))
        pts = foot_points_world(sole, ank_xy, psi_f)
        lowest[i] = int(np.argmin(pts[:, 1]))
        rel_y[i] = pts[lowest[i], 1]
        xrel[i] = pts[:, 0]

    stance = p < p_to
    swing = ~stance
    y_stance = -rel_y
    i_to = int(np.searchsorted(p, p_to))
    offset = y_stance[i_to - 1] - pelvis_ty[i_to - 1]
    delta = y_stance[0] - (pelvis_ty[-1] + offset)
    ramp = np.zeros(n)
    ramp[swing] = (p[swing] - p_to) / (1 - p_to)
    y_swing = pelvis_ty + offset + ramp * delta
    y_hip = np.where(stance, y_stance, y_swing)
    y_hip = np.maximum(y_hip, y_stance + 0.004 * swing)
    y_hip = gaussian_filter1d(y_hip, 2.0, mode="wrap")
    y_hip = np.maximum(y_hip, y_stance)

    dt = stride_s / n
    u = (np.roll(xrel, -1, axis=0) - np.roll(xrel, 1, axis=0)) / (2 * dt)
    u_contact = u[np.arange(n), lowest]
    vx = np.where(stance, follow * (-v - u_contact), 0.0)
    vx[swing] = -vx[stance].sum() / swing.sum()
    vx = gaussian_filter1d(vx, 3.0, mode="wrap")
    vx -= vx.mean()
    x_hip = np.cumsum(vx) * dt
    x_hip -= x_hip.mean()

    return dict(p=p, tilt=tilt, hip=hip, knee=knee, ankle=ankle, y_hip=y_hip, x_hip=x_hip, p_to=p_to,
                stance=stance, rel_y=rel_y, lowest=lowest, T=stride_s, v=v)
