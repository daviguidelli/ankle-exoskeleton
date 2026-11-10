import os, sys, json, glob
import numpy as np
import trimesh

STL_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]

ORIGIN_MM = np.array([641.67, 901.23, 64.91])
MM_TO_M = 1e-3
DROP_KEYS = ["M2.5", "M3_", "Nut", "92000A024"]
TARGET_FACES = {"AK45-10": 12000, "default": 2500}
RULES = [
    ("5_MotorCablePulley-2", "foot", "alu"),
    ("5_CableTensioner-2", "foot", "accent"),
    ("5_2Foot", "foot", "foot"),
    ("5_2Shaft", "foot", "steel"),
    ("4_Inner_Shaft", "foot", "steel"),
    ("5_MotorCablePulley-1", "mpulley", "alu"),
    ("5_CableTensioner-1", "mpulley", "accent"),
    ("AK45-10", "shank", "motor"),
    ("5_Shank_Section_Motor", "shank", "pla"),
    ("4_Shank_Section_Inside", "shank", "pla"),
    ("5_newadaptor", "shank", "pla"),
    ("4390N125", "shank", "steel"),
    ("Same_Sky", "shank", "encoder"),
]
COLORS = {
    "alu": [0.78, 0.80, 0.84, 1.0], "accent": [0.95, 0.52, 0.12, 1.0], "foot": [0.80, 0.86, 0.93, 1.0],
    "steel": [0.62, 0.64, 0.68, 1.0], "motor": [0.16, 0.17, 0.20, 1.0], "pla": [0.90, 0.91, 0.93, 1.0],
    "encoder": [0.07, 0.07, 0.08, 1.0],
}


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


def classify(name):
    if any(k in name for k in DROP_KEYS):
        return None
    for key, grp, mat in RULES:
        if key in name:
            return grp, mat
    return "shank", "steel"


def main():
    os.makedirs(os.path.join(OUT_DIR, "mesh"), exist_ok=True)
    manifest = []
    for f in sorted(glob.glob(os.path.join(STL_DIR, "*.STL"))):
        short = os.path.basename(f).replace("Exo_Iteration_5.2 - ", "").replace(".STL", "")
        c = classify(short)
        if c is None:
            continue
        grp, mat = c
        m = trimesh.load(f, force="mesh")
        m.apply_translation(-ORIGIN_MM)
        m.apply_scale(MM_TO_M)
        target = TARGET_FACES["AK45-10"] if "AK45-10" in short else TARGET_FACES["default"]
        m = reduce(m, target)
        idx = len(manifest)
        fn = "p%02d.stl" % idx
        m.export(os.path.join(OUT_DIR, "mesh", fn))
        b = m.bounds * 1000
        manifest.append(dict(file=fn, name=short, group=grp, material=mat, rgba=COLORS[mat],
                             faces=int(len(m.faces)), bbox_mm=[b[0].round(1).tolist(), b[1].round(1).tolist()]))
    json.dump(manifest, open(os.path.join(OUT_DIR, "manifest.json"), "w"), indent=1)
    for g in ("foot", "shank", "mpulley"):
        sel = [p for p in manifest if p["group"] == g]
        lo = np.min([p["bbox_mm"][0] for p in sel], axis=0); hi = np.max([p["bbox_mm"][1] for p in sel], axis=0)
        print(f"{g:8s} parts {len(sel):2d} faces {sum(p['faces'] for p in sel):6d}  bbox_mm lo {lo} hi {hi}")
    print("kept", len(manifest), "of", len(glob.glob(os.path.join(STL_DIR, '*.STL'))))


main()
