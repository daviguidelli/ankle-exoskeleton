"""Showcase meshes from a SolidWorks STL export: python showcase/prep_meshes.py <stl_folder> showcase/meshes"""
import sys
import os
import glob
import json
import numpy as np
import trimesh
import fast_simplification

SRC = sys.argv[1]
OUT = sys.argv[2]
ANKLE = np.array([642.7, 904.6, 0.0])
R = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
MAX_FACES = 12000

GROUPS = [
    ("92000A118", "metal", "foot"),
    ("HeelSector", "frame", "foot"),
    ("AK45", "motor", "shank"),
    ("Encoder", "encoder", "shank"),
    ("Bearing", "metal", "shank"),
    ("Screw", "metal", "shank"),
    ("Bolt", "metal", "shank"),
    ("Nut", "metal", "shank"),
    ("Inner_Shaft", "metal", "foot"),
    ("2Shaft", "metal", "foot"),
    ("MotorCablePulley", "pulley", "spool"),
    ("CableTensioner", "metal", "spool"),
    ("Tube", "tube", "shank"),
    ("Shank_Section", "frame", "shank"),
    ("Medial_Section", "frame", "shank"),
    ("FootSection", "frame", "foot"),
]


def classify(name):
    for key, mat, body in GROUPS:
        if key in name:
            return mat, body
    return "frame", "shank"


def clean(name):
    n = name.split(" - ", 1)[-1].replace(".STL", "")
    return "".join(c if c.isalnum() else "_" for c in n).strip("_")


os.makedirs(OUT, exist_ok=True)
manifest = []
for f in sorted(glob.glob(os.path.join(SRC, "*.STL"))):
    m = trimesh.load(f, force="mesh")
    v, fc = m.vertices, m.faces
    lim = 1500 if np.linalg.norm(m.extents) < 25 else MAX_FACES
    for _ in range(3):
        if len(fc) <= lim:
            break
        v, fc = fast_simplification.simplify(v, fc, target_reduction=1 - lim / len(fc))
    v = ((v - ANKLE) @ R.T) * 1e-3
    name = clean(os.path.basename(f))
    mat, body = classify(name)
    out = trimesh.Trimesh(v, fc, process=True)
    out.export(os.path.join(OUT, name + ".stl"))
    manifest.append(dict(name=name, material=mat, body=body, faces=int(len(out.faces)),
                         lo=np.round(out.bounds[0] * 1e3, 2).tolist(), hi=np.round(out.bounds[1] * 1e3, 2).tolist()))
    print(f"{name:60s} {mat:8s} {body:6s} {len(out.faces):6d}")

with open(os.path.join(OUT, "manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=1)
