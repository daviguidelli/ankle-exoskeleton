"""LinkedIn-style videos of AB06 walking at 1.2 m/s: one with the HUD and graphs, one clean.
Usage: python showcase/showcase.py   (NFRAMES=24 for a quick test)"""
import os
import sys
import json
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from config import CURVES_CSV, DEFAULT, FPS, H_VIEW, L_SHANK, L_THIGH, SUMMARY_CSV, W_FULL, W_TOT
from exo.assist import fit_assist
from exo.cable import make_cable
from exo.gait import load_curves, load_summary
from exo.hud import Hud, font, headroom_state
from exo.kinematics import build_cycle, chain, load_sole
import scene as it7
import stills as final_render

V = 1.2
SLOW = 0.5
N_STRIDES = 5
OUT = os.path.join(REPO, "outputs", "showcase")
os.makedirs(OUT, exist_ok=True)
N_SLATS, PITCH = 22, 0.09

curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
P = DEFAULT
cab = make_cable(P)
Pv, dyn, limit = fit_assist(cab, curves[V], summary[V], P)
T = summary[V]["stride_time_s"]
hud = Hud(dyn, V, T, Pv)
cyc = build_cycle(curves[V], V, T, load_sole())
ank_curve = curves[V]["ankle_angle_l_mean"]


def leg_to_knee():
    st = [(-45, -2, 31, 26, 55), (0, -4, 33, 27.5, 54), (50, -4, 37, 30, 52), (110, -6, 43, 30.5, 51),
          (175, -8, 50, 31.5, 51), (215, -10, 56, 41, 52), (280, -12, 59, 46, 52), (360, -10, 56, 45, 52),
          (420, -6, 50, 44, 52), (L_SHANK * 1e3, -2, 46, 44, 52)]
    rings = []
    for z, xc, a, b, yc in st:
        x, y = it7.superellipse(a, b, 2.2, 96)
        rings.append(np.c_[xc + x, yc + y, np.full(96, z)])
    m = it7.loft(rings)
    m.apply_scale(1e-3)
    m.export(os.path.join(it7.MESH, "acc_leg.stl"))


def environment():
    slats = "".join(f'<body name="s{i}" mocap="true"><geom type="box" size="0.006 0.21 0.0006" material="slat"/></body>'
                    for i in range(N_SLATS))
    return f"""
    <light pos="0.9 1.4 2.2" dir="-0.35 -0.55 -0.9" diffuse="0.55 0.55 0.55" specular="0.25 0.25 0.25" castshadow="true"/>
    <light pos="-1.2 0.6 1.4" dir="0.6 -0.3 -0.6" diffuse="0.28 0.29 0.31" castshadow="false"/>
    <light pos="0.2 -1.5 1.2" dir="-0.1 0.8 -0.5" diffuse="0.22 0.22 0.24" castshadow="false"/>
    <geom type="plane" pos="0 0 -0.16" size="6 6 0.1" material="floor"/>
    <geom type="box" pos="0 0.05 -0.016" size="1.0 0.23 0.015" material="belt"/>
    <geom type="box" pos="0 0.05 -0.09" size="1.02 0.21 0.07" material="deck"/>
    <geom type="box" pos="0 0.31 -0.075" size="1.04 0.035 0.072" material="rail"/>
    <geom type="box" pos="0 -0.21 -0.075" size="1.04 0.035 0.072" material="rail"/>
    <geom type="box" pos="0 0.31 0.001" size="1.04 0.032 0.004" material="railtop"/>
    <geom type="box" pos="0 -0.21 0.001" size="1.04 0.032 0.004" material="railtop"/>
    <geom type="box" pos="1.12 0.05 -0.03" size="0.09 0.29 0.13" material="rail"/>
    {slats}"""


def build_xml():
    xml, _ = final_render.build()
    leg_to_knee()
    head, rest = xml.split("<worldbody>", 1)
    body, tail = rest.rsplit("</worldbody>", 1)
    lines = body.split("\n")
    moved = [l for l in lines if "<light" not in l and "<camera" not in l]
    mats = ('<texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.93 0.94" rgb2="0.895 0.905 0.92" width="512" height="512"/>'
            '<material name="floor" texture="grid" texrepeat="14 14" reflectance="0.08" specular="0.1"/>'
            '<material name="belt" rgba="0.11 0.115 0.125 1" specular="0.15" shininess="0.2"/>'
            '<material name="slat" rgba="0.20 0.21 0.23 1" specular="0.1"/>'
            '<material name="deck" rgba="0.24 0.25 0.27 1" specular="0.2"/>'
            '<material name="rail" rgba="0.70 0.72 0.75 1" specular="0.7" shininess="0.8" reflectance="0.1"/>'
            '<material name="railtop" rgba="0.12 0.12 0.13 1" specular="0.2"/>')
    head = head.replace('<texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.98" rgb2="0.78 0.80 0.84" width="256" height="256"/>',
                        '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.985 0.988 0.995" rgb2="0.86 0.88 0.91" width="512" height="512"/>')
    head = head.replace("</asset>", mats + "</asset>")
    head = head.replace('<global offwidth="1920" offheight="1080"/>',
                        '<global offwidth="1920" offheight="1080"/><map znear="0.004" shadowclip="1.5" shadowscale="0.6"/>')
    head = head.replace('<quality shadowsize="4096"/>', '<quality shadowsize="8192" offsamples="8"/>')
    head = head.replace('<headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>',
                        '<headlight ambient="0.30 0.30 0.31" diffuse="0.22 0.22 0.22" specular="0.05 0.05 0.05"/>')
    world = (environment()
             + f'<body name="thigh" mocap="true"><geom type="capsule" fromto="0 0.052 0 0 0.052 {L_THIGH:.4f}" size="0.058" material="skin"/>'
               f'<geom type="sphere" pos="0 0.052 0" size="0.050" material="skin"/></body>'
             + '<body name="rig" mocap="true">' + "\n".join(moved) + "</body>")
    return head + "<worldbody>" + world + "</worldbody>" + tail


def qy(th):
    return np.array([np.cos(th / 2), 0, np.sin(th / 2), 0])


def Ry(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def at(arr, p):
    n = len(arr)
    return float(np.interp(p % 1.0, np.arange(n + 1) / n, np.append(arr, arr[0])))


def main():
    xml = build_xml()
    open(os.path.join(OUT, "showcase.xml"), "w").write(xml)
    tw = it7.Twin(xml)
    m, d = tw.m, tw.d
    rig, thigh = m.body("rig").mocapid[0], m.body("thigh").mocapid[0]
    sid = [m.body(f"s{i}").mocapid[0] for i in range(N_SLATS)]
    tw.L0 = tw.set(np.radians(ank_curve.max()), 0.0)

    n = len(cyc["p"])
    poses = [chain(cyc["tilt"][i], cyc["hip"][i], cyc["knee"][i], cyc["ankle"][i], np.array([cyc["x_hip"][i], cyc["y_hip"][i]])) for i in range(n)]
    ank_xy = np.array([q[4] for q in poses])
    cam_x = gaussian_filter1d(ank_xy[:, 0], 10, mode="wrap")
    cam_ax = gaussian_filter1d(ank_xy[:, 0], 6, mode="wrap")
    cam_ay = gaussian_filter1d(ank_xy[:, 1], 6, mode="wrap")

    def pose(p, belt_x):
        g = lambda k: at(cyc[k], p)
        hip_xy = np.array([g("x_hip"), g("y_hip")])
        psi_t, psi_s, psi_f, knee_xy, ankle_xy = chain(g("tilt"), g("hip"), g("knee"), g("ankle"), hip_xy)
        d.mocap_pos[rig] = [ankle_xy[0], 0, ankle_xy[1]]
        d.mocap_quat[rig] = qy(-psi_s)
        d.mocap_pos[thigh] = [knee_xy[0], 0, knee_xy[1]]
        d.mocap_quat[thigh] = qy(-psi_t)
        L = N_SLATS * PITCH
        for i, s in enumerate(sid):
            d.mocap_pos[s] = [((i * PITCH + belt_x) % L) - L / 2, 0.05, 0.0002]
        return Ry(-psi_s), g("ankle")

    W_CLOSE = W_TOT - W_FULL
    r_full = mujoco.Renderer(m, H_VIEW, W_FULL)
    r_close = mujoco.Renderer(m, H_VIEW, W_CLOSE)
    r_wide = mujoco.Renderer(m, 1080, 960)
    opt = mujoco.MjvOption()
    scn_flags = [(mujoco.mjtRndFlag.mjRND_SHADOW, 1), (mujoco.mjtRndFlag.mjRND_REFLECTION, 1)]
    for r in (r_full, r_close, r_wide):
        for f, v in scn_flags:
            r.scene.flags[f] = v

    c_side = mujoco.MjvCamera(); c_side.azimuth = -90; c_side.elevation = -5
    c_rear = mujoco.MjvCamera(); c_rear.azimuth = -38; c_rear.elevation = -13

    n_frames = int(os.environ.get("NFRAMES", round(N_STRIDES * T / SLOW * FPS)))
    wA = imageio.get_writer(os.path.join(OUT, "AB06_1.2ms_with_graphs.mp4"), fps=FPS, codec="libx264", macro_block_size=1,
                            output_params=["-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p"])
    wB = imageio.get_writer(os.path.join(OUT, "AB06_1.2ms_clean.mp4"), fps=FPS, codec="libx264", macro_block_size=1,
                            output_params=["-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p"])
    f_title, f_sub = font(30, True), font(19)
    phi = 0.0
    for k in range(n_frames):
        t_real = k / FPS * SLOW
        p = (t_real / T) % 1.0
        R, ang = pose(p, -V * t_real)
        phi = tw.solve(np.radians(ang), phi)
        A = np.array([at(cam_ax, p), 0, at(cam_ay, p)])
        look_close = A + R @ np.array([-0.03, 0.085, 0.03])

        c_side.distance, c_side.lookat[:] = 1.75, [at(cam_x, p) + 0.12, 0.05, 0.46]
        c_rear.distance, c_rear.lookat[:] = 0.36, look_close
        r_full.update_scene(d, c_side, scene_option=opt); full = r_full.render().copy()
        r_close.update_scene(d, c_rear, scene_option=opt); close = r_close.render().copy()
        g = lambda key: at(dyn[key], p)
        rpm, lim, tau_m = g("rpm"), g("rpm_lim"), g("tau_m")
        ht, hc = headroom_state(rpm, lim, tau_m)
        vals = dict(ang=ang, tau_a=g("tau_a"), T=g("tension"), rpm=rpm, tau_m=tau_m, cur=g("cur"), head_txt=ht, head_col=hc)
        wA.append_data(hud.compose(full, close, p, vals))

        c_side.distance, c_side.lookat[:] = 1.55, [at(cam_x, p) + 0.10, 0.05, 0.50]
        r_wide.update_scene(d, c_side, scene_option=opt); left = r_wide.render().copy()
        c_rear.distance = 0.42
        r_wide.update_scene(d, c_rear, scene_option=opt); right = r_wide.render().copy()
        img = Image.fromarray(np.concatenate([left, right], 1))
        dr = ImageDraw.Draw(img)
        dr.line([(960, 0), (960, 1080)], fill=(214, 217, 223), width=2)
        dr.text((48, 40), "Powered ankle exoskeleton", font=f_title, fill=(28, 30, 34))
        dr.text((48, 82), "Cable drive with a 55 mm heel sector  ·  simulated walking at 1.2 m/s", font=f_sub, fill=(90, 94, 102))
        dr.text((48, 116), "Design simulation driven by measured human gait (Camargo et al. 2021, subject AB06)", font=font(15), fill=(120, 124, 132))
        wB.append_data(np.asarray(img))
    wA.close(); wB.close()
    print(json.dumps(dict(frames=n_frames, seconds=n_frames / FPS, assist_pct=Pv.assist_pct, assist_Nm=round(Pv.assist_peak_nm, 1)), indent=1))


if __name__ == "__main__":
    main()
