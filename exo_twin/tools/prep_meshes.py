"""Turns a SolidWorks STL export into the meshes and geometry the twin uses.

Usage: python tools/prep_meshes.py <folder_with_STLs> assets
Writes assets/mesh/pNN.stl, assets/manifest.json and assets/geometry.json.
Frame: origin on the ankle shaft axis (midway between the two shafts), x toward the heel, y up the shank, metres.
Everything the cable model needs (motor pulley, anchor post, foot bottom) is measured from the CAD, so a new
export only needs this script rerun.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import trimesh

STL_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
MM_TO_M = 1e-3
SECTOR_CABLE_RADIUS = 0.001   # 2 mm Dyneema: cable centreline sits 1 mm above the groove bottom
SECTOR_CRIMP_DEG = -50.0      # crimp hole on IT7_HeelSector, degrees from +x (toward the heel)
DROP_KEYS = ["M2.5", "M3_", "Nut", "92000A024"]
TARGET_FACES = {"AK45-10": 12000, "default": 2500}
RULES = [
    ("FootSection", "foot", "foot"),
    ("HeelSector", "foot", "foot"),
    ("92000A118", "foot", "steel"),
    ("2Shaft", "foot", "steel"),
    ("Inner_Shaft", "foot", "steel"),
    ("MotorCablePulley", "mpulley", "alu"),
    ("CableTensioner", "mpulley", "accent"),
    ("AK45-10", "shank", "motor"),
    ("Shank_Section_Motor", "shank", "pla"),
    ("Shank_Section_Inside", "shank", "pla"),
    ("Medial_Section", "shank", "pla"),
    ("Tube", "shank", "tube"),
    ("newadaptor", "shank", "pla"),
    ("4390N125", "shank", "steel"),
    ("Encoder", "shank", "encoder"),
]
COLORS = {
    "alu": [0.78, 0.80, 0.84, 1.0], "accent": [0.95, 0.52, 0.12, 1.0], "foot": [0.80, 0.86, 0.93, 1.0],
    "steel": [0.62, 0.64, 0.68, 1.0], "motor": [0.16, 0.17, 0.20, 1.0], "pla": [0.90, 0.91, 0.93, 1.0],
    "encoder": [0.07, 0.07, 0.08, 1.0], "tube": [0.80, 0.90, 1.00, 0.40],
}


def short_name(path):
    n = os.path.basename(path).rsplit(".", 1)[0]
    n = n.split(" - ", 1)[-1]
    return re.sub(r"^IT\d", "", n)


def classify(name):
    if any(k in name for k in DROP_KEYS):
        return None
    for key, grp, mat in RULES:
        if key in name:
            return grp, mat
    return "shank", "steel"


def cluster(m, cell):
    q = np.round(np.asarray(m.vertices) / cell).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    verts = np.zeros((len(uq), 3)); cnt = np.zeros(len(uq))
    np.add.at(verts, inv, np.asarray(m.vertices)); np.add.at(cnt, inv, 1)
    verts /= cnt[:, None]
    f = inv[np.asarray(m.faces)]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    out = trimesh.Trimesh(verts, f[ok], process=True)
    out.remove_unreferenced_vertices()
    return out


def reduce(m, target):
    if len(m.faces) <= target:
        return m
    try:
        r = m.simplify_quadric_decimation(face_count=target)
        if len(r.faces) <= 1.3 * target:
            return r
        m = r
    except Exception:
        pass
    cell = 0.0005
    while len(m.faces) > 1.3 * target and cell < 0.02:
        m = cluster(m, cell)
        cell *= 1.35
    return m


def centre(m):
    b = m.bounds
    return (b[0] + b[1]) / 2


def find(parts, key):
    hits = [m for n, m in parts.items() if key in n]
    if not hits:
        raise SystemExit(f"no part containing '{key}' in {STL_DIR}")
    return hits[0]


def anchor_post(foot, z):
    best = None
    for dz in (0.0, -0.0005, 0.0005, -0.001, 0.001):
        sec = foot.section(plane_origin=[0, 0, z + dz], plane_normal=[0, 0, 1])
        if sec is None:
            continue
        for loop in sec.discrete:
            c = loop[:, :2].mean(0)
            r = np.hypot(*(loop[:, :2] - c).T)
            if r.max() - r.min() < 0.0004 and r.mean() < 0.008 and c[0] > 0.02 and (best is None or c[0] > best[0][0]):
                best = (c, r.mean())
        if best:
            return best
    raise SystemExit("could not find a round cable post on the foot at the cable plane")


def groove_bottom(mesh, c, n=72):
    """Groove bottom radius around the z axis through c: rays aimed at the axis on the part's mid-plane,
    first hit taken at many angles, median kept so holes and pockets do not bias it."""
    z = (mesh.bounds[0, 2] + mesh.bounds[1, 2]) / 2
    rmax = float(np.hypot(*(mesh.vertices[:, :2] - c).T).max())
    hits = []
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([np.cos(t), np.sin(t), 0.0])
        o = np.array([c[0], c[1], z]) + d * (rmax + 0.01)
        loc, _, _ = mesh.ray.intersects_location([o], [-d])
        if len(loc):
            hits.append(np.hypot(*(loc[:, :2] - c).T).max())
    return float(np.median(hits))


def main():
    files = sorted(f for f in glob.glob(os.path.join(STL_DIR, "*.STL")) + glob.glob(os.path.join(STL_DIR, "*.stl")))
    raw = {short_name(f): trimesh.load(f, force="mesh") for f in files}
    a, b = centre(find(raw, "Inner_Shaft")), centre(find(raw, "2Shaft"))
    origin_mm = np.array([a[0], a[1], (a[2] + b[2]) / 2])

    os.makedirs(os.path.join(OUT_DIR, "mesh"), exist_ok=True)
    for old in glob.glob(os.path.join(OUT_DIR, "mesh", "p*.stl")):
        os.remove(old)
    manifest, full, seen = [], {}, set()
    for name in sorted(raw):
        c = classify(name)
        key = tuple(raw[name].bounds.round(2).ravel())
        if c is None or key in seen:
            continue
        seen.add(key)
        grp, mat = c
        m = raw[name].copy()
        m.apply_translation(-origin_mm)
        m.apply_scale(MM_TO_M)
        full[name] = m.copy()
        m = reduce(m, TARGET_FACES["AK45-10"] if "AK45-10" in name else TARGET_FACES["default"])
        fn = "p%02d.stl" % len(manifest)
        m.export(os.path.join(OUT_DIR, "mesh", fn))
        bb = m.bounds * 1000
        manifest.append(dict(file=fn, name=name, group=grp, material=mat, rgba=COLORS[mat], faces=int(len(m.faces)),
                             bbox_mm=[bb[0].round(1).tolist(), bb[1].round(1).tolist()]))
    json.dump(manifest, open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=1)

    pulley = find(full, "MotorCablePulley")
    pb = pulley.bounds
    motor_c = centre(pulley)
    r_flange = float(np.mean(pb[1, :2] - pb[0, :2]) / 2)
    r_motor = groove_bottom(pulley, motor_c[:2]) + SECTOR_CABLE_RADIUS
    cable_z = float(motor_c[2])
    foot = find(full, "FootSection")
    sector = [m for n, m in full.items() if "HeelSector" in n]
    if sector:
        sv = sector[0].vertices
        zmid = (sv[:, 2].min() + sv[:, 2].max()) / 2
        groove_r = groove_bottom(sector[0], np.zeros(2))
        r_sector = groove_r + SECTOR_CABLE_RADIUS
        sector_z = float(zmid)
    else:
        post_c, r_post = anchor_post(foot, cable_z)
    fv = foot.vertices
    tube = [m for n, m in full.items() if "Tube" in n]
    if tube:
        tv = tube[0].vertices
        top = tv[tv[:, 1] > tv[:, 1].max() - 0.0003][:, :2].mean(0)
        bot = tv[tv[:, 1] < tv[:, 1].min() + 0.0003][:, :2].mean(0)
    geo = {
        "source": os.path.basename(os.path.normpath(STL_DIR)),
        "frame": "origin on the ankle shaft axis, x toward the heel, y up the shank, z lateral; metres",
        "cad_origin_mm": origin_mm.round(3).tolist(),
        "motor_center": [round(float(motor_c[0]), 6), round(float(motor_c[1]), 6)],
        "r_motor": round(r_motor, 6),

        "cable_z": round(cable_z, 6),
        "foot_bottom_y": round(float(fv[:, 1].min()), 6),
        "foot_x_range": [round(float(fv[:, 0].min()), 6), round(float(fv[:, 0].max()), 6)],
    }
    if sector:
        geo["r_sector"] = round(r_sector, 6)
        geo["sector_groove_r"] = round(groove_r, 6)
        geo["sector_z"] = round(sector_z, 6)
        geo["sector_crimp_deg"] = SECTOR_CRIMP_DEG
        geo["cable_z"] = round((cable_z + sector_z) / 2, 6)
    else:
        geo["anchor_center"] = [round(float(post_c[0]), 6), round(float(post_c[1]), 6)]
        geo["r_anchor"] = round(float(r_post), 6)
    if tube:
        geo["tube_top"] = [round(float(x), 6) for x in top]
        geo["tube_exit"] = [round(float(x), 6) for x in bot]
    json.dump(geo, open(os.path.join(OUT_DIR, "geometry.json"), "w"), indent=1)
    for k, v in geo.items():
        print(f"{k:15s} {v}")
    print("kept", len(manifest), "of", len(files), "parts")


main()
