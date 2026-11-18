"""MuJoCo scene: CAD parts, leg, treadmill, cameras. MuJoCo only draws here. GUIDE.md section 6."""
import json

import mujoco
import numpy as np

from config import (ASSETS, BELT_PITCH, CABLE_Z, CLOSE_VIEW_M, DEFAULT, FULL_VIEW_M, H_TOT, H_VIEW, L_SHANK, L_THIGH,
                    N_STRIPES, W_CLOSE, W_FULL, W_TOT, Z_CAM)
from exo.kinematics import chain

RY_PI = np.diag([-1.0, 1.0, -1.0])
LEG = "0.30 0.31 0.34 1"
EXO_RGBA = "0.06 0.06 0.07 1"
MIRROR = True  # show it walking to the right, exo still facing the camera
SEE_THROUGH = {"Shank_Section_Motor": 0.22, "AK45-10": 0.40}  # alpha in the close-up only


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return q


def build_xml(mesh_dir, manifest):
    assets, groups = [], {"foot": [], "shank": [], "mpulley": []}
    for i, part in enumerate(manifest):
        assets.append(f'<mesh name="m{i}" file="{part["file"]}"/>')
        rgba = EXO_RGBA
        groups[part["group"]].append(f'<geom name="part{i}" type="mesh" mesh="m{i}" rgba="{rgba}" contype="0" conaffinity="0"/>')
    stripes = "".join(
        f'<body name="stripe{i}" mocap="true"><geom type="box" size="0.008 0.02 0.001" rgba=".66 .68 .72 1" contype="0" conaffinity="0"/></body>'
        for i in range(N_STRIPES))
    return f"""
<mujoco>
 <compiler meshdir="{mesh_dir}"/>
 <visual>
  <global offwidth="{W_TOT}" offheight="{H_TOT}"/>
  <quality shadowsize="1024"/>
  <headlight ambient=".42 .42 .42" diffuse=".38 .38 .38" specular="0 0 0"/>
 </visual>
 <asset>
  <texture name="sky" type="skybox" builtin="flat" rgb1=".957 .961 .969" rgb2=".957 .961 .969" width="32" height="32"/>
  <material name="matte" specular="0" shininess="0" reflectance="0"/>
  {''.join(assets)}
 </asset>
 <default><geom material="matte"/></default>
 <worldbody>
  <light directional="true" pos="0 3 -3" dir="0.25 -0.55 0.8" diffuse=".30 .30 .30" specular="0 0 0"/>
  <geom type="box" pos="0 -0.03 0" size="1.8 0.03 0.25" rgba=".14 .15 .17 1" contype="0" conaffinity="0"/>
  {stripes}
  <body name="pelvis" mocap="true"><geom type="sphere" size="0.046" rgba="{LEG}" contype="0" conaffinity="0"/></body>
  <body name="thigh" mocap="true"><geom type="capsule" fromto="0 0 0 0 -{L_THIGH} 0" size="0.042" rgba="{LEG}" contype="0" conaffinity="0"/></body>
  <body name="shank_leg" mocap="true"><geom type="sphere" size="0.035" rgba="{LEG}" contype="0" conaffinity="0"/><geom type="capsule" fromto="0 0 0 0 -{L_SHANK} 0" size="0.030" rgba="{LEG}" contype="0" conaffinity="0"/></body>
  <body name="g_foot" mocap="true">{''.join(groups['foot'])}</body>
  <body name="g_shank" mocap="true">{''.join(groups['shank'])}</body>
  <body name="g_mpulley" mocap="true">{''.join(groups['mpulley'])}</body>
  <camera name="full" projection="orthographic" fovy="{FULL_VIEW_M}" pos="-0.07 0.55 {Z_CAM}" xyaxes="-1 0 0 0 1 0"/>
  <camera name="close" projection="orthographic" fovy="{CLOSE_VIEW_M}" pos="0 0 {Z_CAM}" xyaxes="-1 0 0 0 1 0"/>
 </worldbody>
</mujoco>"""


class Scene:
    def __init__(self, P=DEFAULT):
        self.motor_c = np.array([P.motor_center[0], P.motor_center[1], 0.0])
        manifest = json.load(open(ASSETS / "manifest.json"))
        self.model = mujoco.MjModel.from_xml_string(build_xml(str(ASSETS / "mesh"), manifest))
        self.data = mujoco.MjData(self.model)
        mocap = lambda n: self.model.body(n).mocapid[0]
        self.body = {n: mocap(n) for n in ["pelvis", "thigh", "shank_leg", "g_foot", "g_shank", "g_mpulley"]}
        self.stripes = [mocap(f"stripe{i}") for i in range(N_STRIPES)]
        self.cam = {n: self.model.camera(n).id for n in ("full", "close")}
        self.see_through = [(self.model.geom(f"part{i}").id, a) for i, part in enumerate(manifest)
                            for key, a in SEE_THROUGH.items() if key in part["name"]]
        self.r_full = mujoco.Renderer(self.model, H_VIEW, W_FULL)
        self.r_close = mujoco.Renderer(self.model, H_VIEW, W_CLOSE)

    def _put(self, name, pos, R):
        i = self.body[name]
        self.data.mocap_pos[i] = pos
        self.data.mocap_quat[i] = quat(R)

    def set_pose(self, hip_xy, tilt, hip, knee, ankle, phi_m, belt_x, pitch=BELT_PITCH):
        psi_t, psi_s, psi_f, knee_xy, ankle_xy = chain(tilt, hip, knee, ankle, np.asarray(hip_xy))
        self._put("pelvis", [hip_xy[0], hip_xy[1], 0], np.eye(3))
        self._put("thigh", [hip_xy[0], hip_xy[1], 0], Rz(psi_t))
        self._put("shank_leg", [knee_xy[0], knee_xy[1], 0], Rz(psi_s))
        A = np.array([ankle_xy[0], ankle_xy[1], 0.0])
        Rs = Rz(psi_s) @ RY_PI
        self._put("g_shank", A, Rs)
        self._put("g_foot", A, Rz(psi_f) @ RY_PI)
        Rp = Rz(phi_m)
        self._put("g_mpulley", A + Rs @ (self.motor_c - Rp @ self.motor_c), Rs @ Rp)
        for i, sid in enumerate(self.stripes):
            x = ((i * pitch + belt_x + 1.4) % (N_STRIPES * pitch)) - 1.4
            self.data.mocap_pos[sid] = [x, -0.03, -0.2495]
        return dict(psi_t=psi_t, psi_s=psi_s, psi_f=psi_f, knee=knee_xy, ankle=A, Rs=Rs)

    def _dot(self, scn, A, Rs, xy, rgba, rad):
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]),
                            A + Rs @ np.array([xy[0], xy[1], CABLE_Z]), np.eye(3).ravel(), np.array(rgba, np.float32))
        scn.ngeom += 1

    def _cable(self, scn, A, Rs, poly, frac):
        col = np.array([0.55, 0.58, 0.62]) * (1 - frac) + np.array([0.93, 0.10, 0.07]) * frac
        rgba = np.append(col, 1.0).astype(np.float32)
        rad = 0.0011 + 0.0011 * frac
        self._dot(scn, A, Rs, poly[0], [0.95, 0.52, 0.12, 1], 0.0034)
        self._dot(scn, A, Rs, poly[-1], [0.95, 0.52, 0.12, 1], 0.0034)
        pts = [A + Rs @ np.array([p[0], p[1], CABLE_Z]) for p in poly]
        for a, b in zip(pts[:-1], pts[1:]):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, a, b)
            scn.ngeom += 1

    def render(self, cam_full_xy, cam_close_xy, A, Rs, poly, frac):
        self.model.cam_pos[self.cam["full"]] = [cam_full_xy[0], cam_full_xy[1], Z_CAM]
        self.model.cam_pos[self.cam["close"]] = [cam_close_xy[0], cam_close_xy[1], Z_CAM]
        mujoco.mj_forward(self.model, self.data)
        out = []
        for renderer, name in ((self.r_full, "full"), (self.r_close, "close")):
            for gid, a in self.see_through:
                self.model.geom_rgba[gid, 3] = a if name == "close" else 1.0
            renderer.update_scene(self.data, camera=name)
            self._cable(renderer.scene, A, Rs, poly, frac)
            out.append(np.ascontiguousarray(renderer.render()[:, ::-1]) if MIRROR else renderer.render().copy())
        return out
