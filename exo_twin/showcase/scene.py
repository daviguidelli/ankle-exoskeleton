"""Showcase scene: the IT7 CAD with a leg, shoe and strap, coloured for presentation, cable as a MuJoCo tendon.
Meshes come from prep_meshes.py (ankle-axis frame: x forward, y lateral, z up, metres)."""
import os
import sys
import json
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "meshes")

P = dict(
    spool_c=(0.95, 96.8, 83.3),
    r_spool=20.0,
    tube_top=(-27.84, 97.35, 58.81),
    tube_bot=(-28.35, 97.35, 14.76),
    post_c=(-58.0, 90.3, -50.0),
    r_post=4.0,
    spool_wrap_at_max_df_deg=20.0,
    stride_time=1.18,
    ankle_target_Nm=10.7,
    motor_limit_Nm=7.0,
    pretension_Nm=0.3,
    assist_center=0.55,
    assist_sigma=0.05,
    pack_V=22.2,
    fps=60,
    strides=2,
)

COL = dict(
    frame="0.17 0.17 0.19 0.55",
    motor="0.10 0.32 0.78 1",
    tube="0.82 0.90 1.00 0.28",
    metal="0.78 0.79 0.82 1",
    encoder="0.86 0.86 0.86 0.22",
    pulley="0.17 0.17 0.19 0.55",
)


AB06 = os.path.join(HERE, "..", "data", "AB06")
SPEED = 1.2


def ab06(speed=SPEED):
    import csv
    rows = list(csv.DictReader(open(AB06 + "_stride_curves.csv")))
    ang = np.array([float(r["ankle_angle_l_mean"]) for r in rows if abs(float(r["speed_mps"]) - speed) < 1e-6])
    summ = [r for r in csv.DictReader(open(AB06 + "_summary.csv")) if abs(float(r["speed_mps"]) - speed) < 1e-6][0]
    return ang[:-1] if len(ang) == 101 else ang, float(summ["stride_time_s"]), float(summ["fastest_pf_pct"])


def gait_ankle_deg_synthetic(s):
    kp = np.array([[0, 0], [7, -6], [15, -2], [30, 5], [45, 10], [52, 6], [62, -18],
                   [68, -15], [75, -6], [85, 2], [93, 1], [100, 0]], float)
    t = kp[:, 0] / 100 * 2 * np.pi
    H = 5
    basis = lambda x: np.column_stack([np.ones_like(x)] + [f(k * x) for k in range(1, H + 1) for f in (np.cos, np.sin)])
    c, *_ = np.linalg.lstsq(basis(t), kp[:, 1], rcond=None)
    return basis(np.asarray(s) * 2 * np.pi) @ c


def superellipse(a, b, n, N):
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return a * np.sign(c) * np.abs(c) ** (2 / n), b * np.sign(s) * np.abs(s) ** (2 / n)


def loft(rings):
    rings = [np.asarray(r) for r in rings]
    N = len(rings[0])
    V = np.vstack(rings)
    F = []
    for k in range(len(rings) - 1):
        o0, o1 = k * N, (k + 1) * N
        for i in range(N):
            j = (i + 1) % N
            F += [[o0 + i, o0 + j, o1 + j], [o0 + i, o1 + j, o1 + i]]
    c0 = len(V); V = np.vstack([V, rings[0].mean(0), rings[-1].mean(0)])
    for i in range(N):
        j = (i + 1) % N
        F += [[c0, j, i], [c0 + 1, (len(rings) - 1) * N + i, (len(rings) - 1) * N + j]]
    m = trimesh.Trimesh(V, np.array(F), process=True)
    m.fix_normals()
    return m


def shoe_meshes():
    xs = np.array([-48, -45, -39, -29, -10, 20, 60, 90, 112, 138, 160, 174, 182], float)
    w = np.array([24, 34, 44, 56, 58, 58, 58, 60, 78, 84, 74, 52, 20], float)
    yc = np.array([49.5, 50.0, 51.3, 54.0, 55.5, 55.5, 55.5, 55.5, 55.5, 55.5, 55.5, 55.5, 55.5])
    zt = np.array([-40, -33, -29, -27, -24, -25, -30, -36, -42, -48, -53, -58, -64], float)
    zb = np.array([-74.5, -74.5, -74.5, -74.5, -74.5, -74.5, -74.0, -73.5, -73.0, -72.0, -70.5, -69.0, -68.0])
    upper, sole = [], []
    for x, ww, c, t, b in zip(xs, w, yc, zt, zb):
        y, z = superellipse(ww / 2, (t - (b + 9)) / 2, 2.8, 64)
        upper.append(np.c_[np.full(64, x), c + y, (t + b + 9) / 2 + z])
        y, z = superellipse(ww / 2 + 1.0, 7, 4.0, 64)
        sole.append(np.c_[np.full(64, x), c + y, b + 7 + z])
    sole[0][:, 0] -= 1.5
    sole[-1][:, 0] += 1.5
    return loft(upper), loft(sole)


def leg_mesh():
    st = [(-45, -2, 31, 26, 55), (0, -4, 33, 27.5, 54), (50, -4, 37, 30, 52), (110, -6, 43, 30.5, 51),
          (175, -8, 50, 31.5, 51), (215, -10, 56, 41, 52), (280, -12, 59, 46, 52), (340, -10, 57, 44, 52)]
    rings = []
    for z, xc, a, b, yc in st:
        x, y = superellipse(a, b, 2.2, 72)
        rings.append(np.c_[xc + x, yc + y, np.full(72, z)])
    return loft(rings)


def band_loop(xc, yc, a, b, n, z0, z1, t=2.0, N=96):
    xo, yo = superellipse(a, b, n, N)
    xi, yi = superellipse(a - t, b - t, n, N)
    rings = [np.c_[xc + xo, yc + yo, np.full(N, z0)], np.c_[xc + xo, yc + yo, np.full(N, z1)],
             np.c_[xc + xi, yc + yi, np.full(N, z1)], np.c_[xc + xi, yc + yi, np.full(N, z0)]]
    V = np.vstack(rings); F = []
    for k in range(4):
        o0, o1 = k * N, ((k + 1) % 4) * N
        for i in range(N):
            j = (i + 1) % N
            F += [[o0 + i, o0 + j, o1 + j], [o0 + i, o1 + j, o1 + i]]
    m = trimesh.Trimesh(V, np.array(F), process=True); m.fix_normals()
    return m


def band_open(path_yz, x0, x1, t=2.0):
    p = np.asarray(path_yz, float)
    d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.c_[-d[:, 1], d[:, 0]]
    a, b = p + nrm * t / 2, p - nrm * t / 2
    N = len(p)
    rings = [np.c_[np.full(N, x0), a], np.c_[np.full(N, x1), a], np.c_[np.full(N, x1), b], np.c_[np.full(N, x0), b]]
    V = np.vstack(rings); F = []
    for k in range(4):
        o0, o1 = k * N, ((k + 1) % 4) * N
        for i in range(N - 1):
            F += [[o0 + i, o0 + i + 1, o1 + i + 1], [o0 + i, o1 + i + 1, o1 + i]]
    for e in (0, N - 1):
        q = [k * N + e for k in range(4)]
        F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    m = trimesh.Trimesh(V, np.array(F), process=True); m.fix_normals()
    return m


def arc_path(y0, y1, z_side, z_top, n=40, k=3.0):
    t = np.linspace(-1, 1, n)
    y = (y0 + y1) / 2 + (y1 - y0) / 2 * t
    z = z_side + (z_top - z_side) * (1 - np.abs(t) ** k)
    return np.c_[y, z]


def make_accessories():
    out = {}
    up, so = shoe_meshes()
    out["shoe_upper"], out["shoe_sole"] = up, so
    out["leg"] = leg_mesh()
    out["strap_leg"] = band_loop(-6, 46.5, 53, 39.5, 2.4, 130, 160)
    for name, m in out.items():
        m.apply_scale(1e-3)
        m.export(os.path.join(MESH, f"acc_{name}.stl"))
    return list(out)


def build_xml(p, acc):
    man = json.load(open(os.path.join(MESH, "manifest.json")))
    sc = np.array(p["spool_c"]) * 1e-3
    r = p["r_spool"] * 1e-3
    w0 = np.radians(p["spool_wrap_at_max_df_deg"])
    anc = np.array([-1.02 * r * np.cos(w0), 0, 1.02 * r * np.sin(w0)])
    pc = np.array(p["post_c"]) * 1e-3
    rp = p["r_post"] * 1e-3
    tt = np.array(p["tube_top"]) * 1e-3
    tb = np.array(p["tube_bot"]) * 1e-3
    f = lambda v: " ".join(f"{x:.6f}" for x in v)

    assets = ['<texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.98" rgb2="0.78 0.80 0.84" width="256" height="256"/>',
              '<material name="metal" rgba="0.80 0.81 0.84 1" specular="1" shininess="0.9" reflectance="0.25"/>',
              '<material name="frame" rgba="0.17 0.17 0.19 0.78" specular="0.4" shininess="0.5"/>',
              '<material name="motor" rgba="0.10 0.32 0.78 1" specular="0.6" shininess="0.6"/>',
              '<material name="tube" rgba="0.82 0.90 1.00 0.28" specular="0.8" shininess="0.9"/>',
              '<material name="encoder" rgba="0.72 0.73 0.75 1" specular="0.4"/>',
              '<material name="skin" rgba="0.86 0.74 0.64 1" specular="0.15" shininess="0.2"/>',
              '<material name="shoe" rgba="0.93 0.93 0.91 1" specular="0.2"/>',
              '<material name="sole" rgba="0.12 0.12 0.13 1"/>',
              '<material name="strap" rgba="0.33 0.36 0.24 1" specular="0.1"/>']
    assets += [f'<mesh name="{q["name"]}" file="{q["name"]}.stl"/>' for q in man]
    assets += [f'<mesh name="acc_{a}" file="acc_{a}.stl"/>' for a in acc]
    mat = dict(frame="frame", motor="motor", tube="tube", metal="metal", encoder="encoder", pulley="frame")

    def geoms(body, off=np.zeros(3)):
        return "".join(f'<geom type="mesh" mesh="{q["name"]}" material="{mat[q["material"]]}" pos="{f(-off)}"/>'
                       for q in man if q["body"] == body)

    xml = f"""
<mujoco model="it7_exo">
  <compiler meshdir="{MESH}" angle="radian"/>
  <option gravity="0 0 0"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
  </visual>
  <default><geom contype="0" conaffinity="0"/></default>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <light pos="0.4 0.6 0.9" dir="-0.4 -0.6 -0.9" diffuse="0.55 0.55 0.55" castshadow="false"/>
    <light pos="-0.5 0.3 0.6" dir="0.5 -0.3 -0.6" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <light pos="0.1 -0.6 0.5" dir="-0.1 0.6 -0.5" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <camera name="lateral" pos="0.050 0.750 0.110" xyaxes="-1 0 0 0 0 1" fovy="32"/>
    <camera name="rear34" mode="targetbody" target="spool" pos="-0.300 0.330 0.020" fovy="32"/>
    <geom type="mesh" mesh="acc_leg" material="skin"/>
    <geom type="mesh" mesh="acc_strap_leg" material="strap"/>
    {geoms("shank")}
    <site name="tube_top" pos="{f(tt)}" size="0.0012" rgba="0 0 0 0"/>
    <site name="tube_bot" pos="{f(tb)}" size="0.0012" rgba="0 0 0 0"/>
    <site name="spool_side" pos="{f(sc + np.array([-0.03, 0, 0.012]))}" size="0.001" rgba="0 0 0 0"/>
    <body name="spool" pos="{f(sc)}">
      <joint name="spool" type="hinge" axis="0 1 0"/>
      {geoms("spool", sc)}
      <geom name="spool_wrap" type="cylinder" euler="1.5708 0 0" size="{r:.5f} 0.0015" rgba="0 0 0 0"/>
      <site name="spool_anchor" pos="{f(anc)}" size="0.001" rgba="0 0 0 0"/>
    </body>
    <body name="foot" pos="0 0 0">
      <joint name="ankle" type="hinge" axis="0 -1 0"/>
      {geoms("foot")}
      <geom type="mesh" mesh="acc_shoe_upper" material="shoe"/>
      <geom type="mesh" mesh="acc_shoe_sole" material="sole"/>
      <geom name="post_wrap" type="cylinder" pos="{f(pc)}" euler="1.5708 0 0" size="{rp:.5f} 0.002" rgba="0 0 0 0"/>
      <site name="post_side" pos="{f(pc + np.array([-0.007, 0, 0.006]))}" size="0.001" rgba="0 0 0 0"/>
      <site name="crimp" pos="{f(pc + np.array([0.0, 0, -1.03 * rp]))}" size="0.0016" rgba="0.75 0.75 0.78 1"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="cable" width="0.001" rgba="0.98 0.45 0.08 1">
      <site site="spool_anchor"/>
      <geom geom="spool_wrap" sidesite="spool_side"/>
      <site site="tube_top"/>
      <site site="tube_bot"/>
      <geom geom="post_wrap" sidesite="post_side"/>
      <site site="crimp"/>
    </spatial>
  </tendon>
</mujoco>
"""
    return xml


class Twin:
    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.ja, self.js = self.m.joint("ankle").qposadr[0], self.m.joint("spool").qposadr[0]
        self.da, self.ds = self.m.joint("ankle").dofadr[0], self.m.joint("spool").dofadr[0]
        self.t = self.m.tendon("cable").id
        self.L0 = None

    def J(self):
        return self.d.ten_J.reshape(self.m.ntendon, self.m.nv)[self.t]

    def set(self, ank, phi):
        self.d.qpos[self.ja], self.d.qpos[self.js] = ank, phi
        mujoco.mj_forward(self.m, self.d)
        return self.d.ten_length[self.t]

    def solve(self, ank, phi):
        for _ in range(60):
            err = self.set(ank, phi) - self.L0
            if abs(err) < 1e-10:
                break
            phi -= err / self.J()[self.ds]
        return phi

    def path(self):
        a, n = self.d.ten_wrapadr[self.t], self.d.ten_wrapnum[self.t]
        return self.d.wrap_xpos[a:a + n].reshape(-1, 3).copy(), self.d.wrap_obj[a:a + n].copy()

    def state(self):
        pts, obj = self.path()
        tt = self.d.site("tube_top").xpos.copy()
        tb = self.d.site("tube_bot").xpos.copy()
        ax = (tb - tt) / np.linalg.norm(tb - tt)
        it = int(np.where(np.all(np.isclose(pts, tb, atol=1e-9), axis=1))[0][0])
        out_dir = pts[it + 1] - tb; out_dir /= np.linalg.norm(out_dir)
        in_dir = tt - pts[it - 2]; in_dir /= np.linalg.norm(in_dir)
        defl_exit = np.degrees(np.arccos(np.clip(ax @ out_dir, -1, 1)))
        defl_entry = np.degrees(np.arccos(np.clip(ax @ in_dir, -1, 1)))
        oop = np.degrees(np.arcsin(abs(out_dir[1])))
        J = self.J()
        return dict(arm=abs(J[self.da]), r_eff=abs(J[self.ds]), defl_exit=defl_exit,
                    defl_entry=defl_entry, out_of_plane=oop)


def run(p, out):
    os.makedirs(out, exist_ok=True)
    acc = make_accessories()
    xml = build_xml(p, acc)
    open(os.path.join(out, "it7_exo.xml"), "w").write(xml)
    tw = Twin(xml)
    curve, st, fpf = ab06()
    p["stride_time"], p["assist_center"] = st, fpf / 100 - 0.08
    n = int(round(st * p["fps"]))
    s = np.arange(n) / n
    ank_deg = np.interp(s, np.arange(len(curve)) / len(curve), curve, period=1.0)
    ank = np.radians(ank_deg)
    tw.L0 = tw.set(ank.max(), 0.0)
    if tw.J()[tw.ds] < 0:
        raise RuntimeError("spool sign")
    rows, phi = [], 0.0
    for i in range(n):
        phi = tw.solve(ank[i], phi)
        rows.append(dict(phi=phi, **tw.state()))
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    g = np.exp(-0.5 * ((s - p["assist_center"]) / p["assist_sigma"]) ** 2)
    ipk = int(np.argmax(g))
    T_peak = p["ankle_target_Nm"] / a["arm"][ipk]
    T = np.maximum(p["pretension_Nm"] / a["r_eff"], T_peak * g)
    tau_m = T * a["r_eff"]
    clipped = tau_m > p["motor_limit_Nm"]
    tau_m = np.minimum(tau_m, p["motor_limit_Nm"]); T = tau_m / a["r_eff"]
    ankle = T * a["arm"]
    lip = 2 * T * np.sin(np.radians(a["defl_exit"]) / 2)
    entry = 2 * T * np.sin(np.radians(a["defl_entry"]) / 2)
    dt = p["stride_time"] / n
    rpm = np.gradient(a["phi"], dt) * 60 / (2 * np.pi)
    rpm_lim = 180 * p["pack_V"] / 24
    exc = (a["phi"] - a["phi"].min()) * p["r_spool"]
    data = dict(stride=s, ankle_deg=ank_deg, spool_deg=np.degrees(a["phi"]), excursion_mm=exc,
                arm_mm=a["arm"] * 1e3, r_eff_mm=a["r_eff"] * 1e3, exit_defl_deg=a["defl_exit"],
                entry_defl_deg=a["defl_entry"], out_of_plane_deg=a["out_of_plane"], tension_N=T,
                motor_Nm=tau_m, ankle_Nm=ankle, lip_force_N=lip, entry_force_N=entry, spool_rpm=rpm)
    with open(os.path.join(out, "stride.csv"), "w") as fh:
        fh.write(",".join(data) + "\n")
        for i in range(n):
            fh.write(",".join(f"{data[k][i]:.6g}" for k in data) + "\n")
    summ = dict(
        cable_length_mm=tw.L0 * 1e3,
        r_eff_mm=[float(a["r_eff"].min() * 1e3), float(a["r_eff"].max() * 1e3)],
        excursion_mm=float(exc.max()),
        arm_mm=[float(data["arm_mm"].min()), float(data["arm_mm"].max())],
        exit_deflection_deg=[float(a["defl_exit"].min()), float(a["defl_exit"].max())],
        entry_deflection_deg=[float(a["defl_entry"].min()), float(a["defl_entry"].max())],
        out_of_plane_deg=[float(a["out_of_plane"].min()), float(a["out_of_plane"].max())],
        peak_tension_N=float(T.max()), peak_motor_Nm=float(tau_m.max()), motor_clipped=bool(clipped.any()),
        peak_ankle_Nm=float(ankle.max()), peak_lip_force_N=float(lip.max()), peak_entry_force_N=float(entry.max()),
        peak_spool_rpm=float(np.abs(rpm).max()), rpm_limit=rpm_lim, params=p)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    plot(data, rpm_lim, os.path.join(out, "stride_signals.png"))
    animate(tw, ank, data, rpm_lim, os.path.join(out, "it7_twin.mp4"), p)
    return summ


def plot(a, rpm_lim, path):
    pct = a["stride"] * 100
    fig, ax = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    panels = [
        (ax[0, 0], [("ankle_deg", "ankle")], "Ankle angle (deg, +DF)"),
        (ax[0, 1], [("excursion_mm", "wound in")], "Cable wound onto spool (mm)"),
        (ax[1, 0], [("arm_mm", "arm")], "Cable moment arm about ankle (mm)"),
        (ax[1, 1], [("exit_defl_deg", "tube exit"), ("entry_defl_deg", "tube entry"), ("out_of_plane_deg", "out of plane at exit")], "Cable bend angles (deg)"),
        (ax[2, 0], [("tension_N", "cable tension"), ("lip_force_N", "force on tube exit lip"), ("entry_force_N", "force on tube entry lip")], "Forces (N)"),
        (ax[2, 1], [("ankle_Nm", "ankle"), ("motor_Nm", "motor")], "Torque (Nm)"),
    ]
    for axx, series, title in panels:
        for k, lab in series:
            axx.plot(pct, a[k], lw=2, label=lab)
        axx.set_title(title, fontsize=11); axx.grid(alpha=0.3)
        if len(series) > 1:
            axx.legend(fontsize=9, frameon=False)
    for axx in ax[2]:
        axx.set_xlabel("Stride (%)")
    fig.suptitle(f"IT7 cable path: spool, tube, heel post  |  peak spool speed {np.abs(a['spool_rpm']).max():.0f} rpm (limit {rpm_lim:.0f} rpm at 22.2 V)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def hud(img, i, a, rpm_lim):
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    fig.figimage(img, 0, 0)
    over = abs(a["spool_rpm"][i]) > rpm_lim
    lines = [f"stride        {a['stride'][i] * 100:5.1f} %",
             f"ankle         {a['ankle_deg'][i]:+6.1f} deg",
             f"cable tension {a['tension_N'][i]:6.0f} N",
             f"moment arm    {a['arm_mm'][i]:6.1f} mm",
             f"ankle torque  {a['ankle_Nm'][i]:6.1f} Nm",
             f"motor torque  {a['motor_Nm'][i]:6.2f} Nm",
             f"exit bend     {a['exit_defl_deg'][i]:6.1f} deg",
             f"exit lip load {a['lip_force_N'][i]:6.0f} N",
             f"spool         {a['spool_rpm'][i]:+6.0f} rpm" + ("  OVER SPEED" if over else "")]
    fig.text(0.012, 0.975, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=13,
             color="#1a1a1a", bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", boxstyle="round,pad=0.5"))
    fig.text(0.26, 0.03, "Lateral view", fontsize=12, color="#333")
    fig.text(0.76, 0.03, "Rear 3/4, cable close-up", fontsize=12, color="#333")
    fig.canvas.draw()
    o = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return o


def animate(tw, ank, a, rpm_lim, path, p):
    W, H = 960, 1080
    rend = mujoco.Renderer(tw.m, H, W)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
    cams = []
    c1 = mujoco.MjvCamera(); c1.lookat[:] = [0.055, 0.06, 0.115]; c1.distance = 0.78; c1.azimuth = -90; c1.elevation = -6
    c2 = mujoco.MjvCamera(); c2.lookat[:] = [-0.035, 0.085, 0.02]; c2.distance = 0.33; c2.azimuth = -40; c2.elevation = -14
    cams = [c1, c2]
    wr = imageio.get_writer(path, fps=p["fps"], codec="libx264", quality=8, macro_block_size=8)
    for _ in range(p["strides"]):
        for i in range(len(ank)):
            tw.set(ank[i], np.radians(a["spool_deg"][i]))
            views = []
            for c in cams:
                rend.update_scene(tw.d, c, scene_option=opt)
                views.append(rend.render().copy())
            wr.append_data(hud(np.concatenate(views, 1), i, a, rpm_lim))
    wr.close(); rend.close()


def still(xml, out, ank_deg=-15.0, phi=None):
    tw = Twin(xml)
    tw.set(np.radians(ank_deg), 0.0)
    rend = mujoco.Renderer(tw.m, 1080, 1440)
    imgs = []
    for az, el, dist, look in [(-90, -6, 0.78, [0.055, 0.06, 0.115]), (-40, -14, 0.33, [-0.035, 0.085, 0.02]),
                               (-140, -18, 0.80, [0.06, 0.05, 0.11]), (0, -5, 0.6, [0.02, 0.06, 0.1])]:
        c = mujoco.MjvCamera(); c.lookat[:] = look; c.distance = dist; c.azimuth = az; c.elevation = el
        rend.update_scene(tw.d, c); imgs.append(rend.render().copy())
    top = np.concatenate(imgs[:2], 1); bot = np.concatenate(imgs[2:], 1)
    imageio.imwrite(out, np.concatenate([top, bot], 0)[::2, ::2])


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out")
    if len(sys.argv) > 2 and sys.argv[2] == "still":
        os.makedirs(out, exist_ok=True)
        acc = make_accessories()
        xml = build_xml(P, acc)
        open(os.path.join(out, "it7_exo.xml"), "w").write(xml)
        still(xml, os.path.join(out, "still.png"))
    else:
        print(json.dumps({k: v for k, v in run(P, out).items() if k != "params"}, indent=2))
