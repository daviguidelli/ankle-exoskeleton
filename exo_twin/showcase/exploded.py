"""Exploded-view animation of the IT7 CAD: orbit, staggered explode, labelled hold, reassembly.
Usage: python showcase/exploded.py   (TEST_T=1,8 renders stills at those seconds instead)"""
import os
import sys
import json
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw

from config import DEFAULT
from exo.cable import make_cable
from exo.hud import font

MESH = os.environ.get("MESH_DIR", os.path.join(HERE, "meshes"))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "..", "outputs", "showcase"))
os.makedirs(OUT, exist_ok=True)
W, H, FPS = 1920, 1080, 30
DUR = 16.0

MAT = dict(frame=("0.18 0.18 0.20 0.93", 0.45, 0.5, 0.0), motor=("0.10 0.32 0.78 1", 0.6, 0.6, 0.0),
           metal=("0.80 0.81 0.84 1", 1.0, 0.9, 0.2), encoder=("0.72 0.73 0.75 1", 0.4, 0.4, 0.0),
           pulley=("0.62 0.64 0.68 1", 0.8, 0.8, 0.1), tube=("0.82 0.90 1.00 0.3", 0.8, 0.9, 0.0))

MAIN = {
    "IT7AK45_10_1": (0, 95, 0), "IT75_MotorCablePulley_1": (0, 48, 0), "IT75_CableTensioner_1": (0, 48, 0),
    "IT75_Shank_Section_Motor_1": (0, 22, 18), "IT7_Medial_Section_1": (0, -70, 8),
    "IT7_FootSection_1": (0, 0, -75), "IT7_HeelSector_1": (-30, 60, -75),
    "IT75_2Shaft_1": (0, 150, 0), "IT74_Inner_Shaft_1": (0, -120, 0), "Encoder_1": (0, 120, 0),
}
OFFS = {"IT7AK45_10_1": (90, -70), "IT75_MotorCablePulley_1": (-40, -120), "IT75_Shank_Section_Motor_1": (-230, -60),
        "IT7_Medial_Section_1": (-200, -40), "IT7_FootSection_1": (-220, 50), "IT7_HeelSector_1": (90, 40),
        "Encoder_1": (110, 30), "IT75_2Shaft_1": (120, -40)}
LABELS = {"IT7AK45_10_1": "AK45-10 motor", "IT75_MotorCablePulley_1": "20 mm cable pulley",
          "IT75_Shank_Section_Motor_1": "Shank section", "IT7_Medial_Section_1": "Medial upright",
          "IT7_FootSection_1": "Foot cradle", "IT7_HeelSector_1": "55 mm heel sector",
          "Encoder_1": "AS5048B encoder", "IT75_2Shaft_1": "Ankle shaft"}


def explode_vectors(man):
    cent = {q["name"]: (np.array(q["lo"]) + np.array(q["hi"])) / 2 for q in man}
    vec = {}
    for q in man:
        n = q["name"]
        if n in MAIN:
            vec[n] = np.array(MAIN[n], float)
        elif "Bearing" in n:
            c = cent[n]
            vec[n] = np.array([0, (c[1] - 55) * 1.3, 0]) if c[1] > 55 else np.array([0, (c[1] - 55) * 1.1, 0])
    for q in man:
        n = q["name"]
        if n in vec:
            continue
        c = cent[n]
        near = min((m for m in MAIN if m in cent), key=lambda m: np.linalg.norm(cent[m] - c))
        side = 1.0 if c[1] > 55 else -1.0
        vec[n] = vec[near] + np.array([0, 28 * side, 0])
    return {k: v * 1e-3 for k, v in vec.items()}, {k: v * 1e-3 for k, v in cent.items()}


def build(man):
    assets = ['<texture name="sky" type="skybox" builtin="gradient" rgb1="0.99 0.99 1.0" rgb2="0.84 0.86 0.90" width="512" height="512"/>',
              '<texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.805 0.815" rgb2="0.775 0.78 0.795" width="512" height="512"/>',
              '<material name="floor" texture="grid" texrepeat="24 24" reflectance="0.05" specular="0" shininess="0"/>']
    assets += [f'<material name="{k}" rgba="{v[0]}" specular="{v[1]}" shininess="{v[2]}" reflectance="{v[3]}"/>' for k, v in MAT.items()]
    assets += [f'<mesh name="{q["name"]}" file="{q["name"]}.stl"/>' for q in man]
    bodies = "".join(f'<body name="b_{q["name"]}" mocap="true"><geom type="mesh" mesh="{q["name"]}" material="{q["material"]}"/></body>' for q in man)
    return f"""<mujoco><compiler meshdir="{MESH}"/>
<visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="8192" offsamples="8"/>
<map znear="0.003" shadowclip="0.6" shadowscale="1.0"/><headlight ambient="0.32 0.32 0.33" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/></visual>
<default><geom contype="0" conaffinity="0"/></default>
<asset>{''.join(assets)}</asset>
<worldbody>
<light directional="true" pos="0.5 0.6 1.6" dir="-0.25 -0.35 -1.0" diffuse="0.48 0.48 0.48" specular="0.25 0.25 0.25" castshadow="true"/>
<light directional="true" pos="-0.8 0.4 0.8" dir="0.6 -0.3 -0.6" diffuse="0.26 0.26 0.28" castshadow="false"/>
<light directional="true" pos="0.1 -0.9 0.6" dir="-0.1 0.8 -0.5" diffuse="0.18 0.18 0.2" castshadow="false"/>
<geom type="plane" pos="0 0 -0.165" size="4 4 0.1" material="floor"/>
{bodies}
</worldbody></mujoco>"""


def cable_world():
    cab = make_cable(DEFAULT)
    poly = cab.polyline(0.0, 0.0, 60)
    y = 0.0983
    return np.array([[-p[0], y, p[1]] for p in poly])


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def project(cam, pt):
    pos, fwd, up = np.array(cam.pos), np.array(cam.forward), np.array(cam.up)
    right = np.cross(fwd, up)
    v = pt - pos
    z = v @ fwd
    if z <= 1e-4:
        return None
    x, y = v @ right, v @ up
    half_h = (cam.frustum_top - cam.frustum_bottom) / 2
    sx = (x / z * cam.frustum_near - cam.frustum_center) / (half_h * W / H)
    sy = (y / z * cam.frustum_near - (cam.frustum_top + cam.frustum_bottom) / 2) / half_h
    return np.array([(sx + 1) / 2 * W, (1 - sy) / 2 * H])


def main():
    man = json.load(open(os.path.join(MESH, "manifest.json")))
    vec, cent = explode_vectors(man)
    m = mujoco.MjModel.from_xml_string(build(man))
    d = mujoco.MjData(m)
    ids = {q["name"]: m.body("b_" + q["name"]).mocapid[0] for q in man}
    order = sorted(vec, key=lambda k: np.linalg.norm(vec[k]))
    delay = {k: 0.55 * i / max(1, len(order) - 1) for i, k in enumerate(order)}
    cable = cable_world()
    r = mujoco.Renderer(m, H, W)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(os.environ.get("REFL", "1"))
    cam = mujoco.MjvCamera()
    f_title, f_sub, f_lab = font(34, True), font(20), font(19, True)
    wr = imageio.get_writer(os.path.join(OUT, "IT7_exploded_view.mp4"), fps=FPS, codec="libx264", macro_block_size=1,
                            output_params=["-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p"])
    n = int(DUR * FPS)
    test = [int(float(x) * FPS) for x in os.environ.get("TEST_T", "").split(",") if x]
    for k in (test or range(n)):
        t = k / FPS
        if t < 2.0:
            e = 0.0
        elif t < 5.0:
            e = (t - 2.0) / 3.0
        elif t < 10.0:
            e = 1.0
        elif t < 13.0:
            e = 1.0 - (t - 10.0) / 3.0
        else:
            e = 0.0
        expanding = t < 7.5
        for name, mid in ids.items():
            if expanding:
                s = ease((e - delay[name] * 0.6) / 0.64)
            else:
                s = 1 - ease(((1 - e) - (0.55 - delay[name]) * 0.6) / 0.64)
            d.mocap_pos[mid] = vec[name] * s
        mujoco.mj_forward(m, d)
        spread = ease(e)
        cam.lookat[:] = [0.01, 0.065 + 0.02 * spread, 0.035 - 0.005 * spread]
        cam.distance = 0.48 + 0.22 * spread
        cam.azimuth = -178 + 60 * (t / DUR)
        cam.elevation = -14 + 5 * np.sin(np.pi * t / DUR)
        r.update_scene(d, cam)
        alpha = float(np.clip(1 - 4 * e, 0, 1))
        if alpha > 0.02:
            rgba = np.array([0.98, 0.45, 0.08, alpha], np.float32)
            for a, b in zip(cable[:-1], cable[1:]):
                if r.scene.ngeom >= r.scene.maxgeom:
                    break
                g = r.scene.geoms[r.scene.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.001, a, b)
                r.scene.ngeom += 1
        img = Image.fromarray(r.render())
        dr = ImageDraw.Draw(img, "RGBA")
        dr.text((64, 52), "Powered ankle exoskeleton", font=f_title, fill=(26, 28, 32))
        dr.text((64, 98), "Iteration 7  ·  exploded view", font=f_sub, fill=(92, 96, 104))
        la = float(np.clip((e - 0.85) / 0.15, 0, 1))
        if la > 0:
            glcam = r.scene.camera[0]
            for name, label in LABELS.items():
                if name not in cent:
                    continue
                p3 = cent[name] + vec[name]
                p2 = project(glcam, p3)
                if p2 is None:
                    continue
                x, y = p2
                ox, oy = OFFS.get(name, (60, -46))
                tx, ty = x + ox, y + oy
                col = (24, 26, 30, int(255 * la))
                dr.line([(x, y), (tx - 6, ty + 14)], fill=(70, 74, 82, int(200 * la)), width=2)
                dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(250, 115, 20, int(255 * la)))
                tw = dr.textlength(label, font=f_lab)
                dr.rounded_rectangle([tx - 10, ty, tx + tw + 10, ty + 30], radius=8, fill=(255, 255, 255, int(215 * la)))
                dr.text((tx, ty + 4), label, font=f_lab, fill=col)
        if test:
            img.save(os.path.join(OUT, f"exp_test_{k}.png"))
        else:
            wr.append_data(np.asarray(img))
    wr.close()
    print("frames", n)


if __name__ == "__main__":
    main()
