"""Reduces one Camargo et al. 2021 subject folder (about 1 GB) to three small files in exo_twin/data/.

Usage: python tools/extract_gait.py <subject_folder> <output_folder>
Example: python tools/extract_gait.py ~/Downloads/Gait\\ Data/AB12 data
Needs only the subject's treadmill ik, id, jp, gcLeft, conditions folders and osimxml.
"""
import glob
import io
import json
import os
import re
import sys

import numpy as np
import scipy.io as sio
from scipy.io.matlab._mio5 import MatFile5Reader

if len(sys.argv) != 3:
    raise SystemExit("usage: python extract_gait.py <subject_folder> <output_folder>")
SUBJECT_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]

FS = 200.0
SPEED_STEP = 0.05
MIN_SPEED = 0.4
MIN_PLATEAU_S = 20.0
TRIM_START_S = 3.0
TRIM_END_S = 1.0
MIN_STRIDE_S = 0.6
MAX_STRIDE_S = 1.8
MIN_STRIDES = 8
N_PTS = 101
WRAP_DROP = 50.0
THIGH_TO_SHANK = 0.88
KIN = ["pelvis_tilt", "pelvis_ty", "hip_flexion_l", "knee_angle_l", "ankle_angle_l"]
MOM = ["ankle_angle_l_moment"]
PWR = ["ankle_angle_l_power"]
CHANNELS = KIN + MOM + PWR


def load_subsystem(path):
    d = sio.loadmat(path)
    raw = d["__function_workspace__"].tobytes()
    hdr = bytearray(128)
    hdr[:19] = b"MATLAB 5.0 MAT-file"
    for i in range(19, 116):
        hdr[i] = 32
    hdr[124:126] = (0x0100).to_bytes(2, "little")
    hdr[126:128] = b"IM"
    rdr = MatFile5Reader(io.BytesIO(bytes(hdr) + raw[8:]), struct_as_record=True, squeeze_me=False)
    rdr.mat_stream.seek(0)
    rdr.guess_byte_order()
    rdr.mat_stream.seek(128)
    rdr.initialize_read()
    out = []
    while not rdr.end_of_stream():
        h, nxt = rdr.read_var_header()
        out.append(rdr.read_var_array(h, process=False))
        rdr.mat_stream.seek(nxt)
    return d, out


def read_table(path):
    d, out = load_subsystem(path)
    cell = out[0]["MCOS"].ravel()[0]["arr"].ravel()[0]
    cols = cell[2].ravel()[0].ravel()
    names = [str(n.ravel()[0]) for n in cell[7].ravel()[0].ravel()]
    return {n: np.asarray(c, dtype=float).ravel() for n, c in zip(names, cols)}


def fill_nan(x):
    bad = np.isnan(x)
    if bad.any() and (~bad).any():
        x = x.copy()
        x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return x


def osim_text(subject_dir):
    files = glob.glob(os.path.join(subject_dir, "osimxml", "*.osim"))
    return open(files[0]).read() if files else None


def subject_mass(txt):
    if txt is None:
        return None
    return sum(float(m) for m in re.findall(r"<mass>\s*([0-9.eE+-]+)\s*</mass>", txt))


def shank_length(txt):
    if txt is None:
        return None
    i = txt.index('<CustomJoint name="ankle_l"')
    blk = txt[i:txt.index("</CustomJoint>", i)]
    m = re.search(r'<PhysicalOffsetFrame name="tibia_l_offset">.*?<translation>(.*?)</translation>', blk, re.S)
    return abs(float(m.group(1).split()[1]))


def find_treadmill(subject_dir):
    for p in sorted(glob.glob(os.path.join(subject_dir, "*", "treadmill"))):
        return p
    raise SystemExit("no treadmill folder found")


def plateaus(speed):
    s_round = np.round(speed / SPEED_STEP) * SPEED_STEP
    edges = np.flatnonzero(np.diff(s_round) != 0) + 1
    for seg in np.split(np.arange(len(s_round)), edges):
        if len(seg) >= MIN_PLATEAU_S * FS and s_round[seg[0]] >= MIN_SPEED:
            yield round(float(s_round[seg[0]]), 2), seg[int(TRIM_START_S * FS): len(seg) - int(TRIM_END_S * FS)]


def strides_for(seg, gc, sig):
    wraps = np.flatnonzero(np.diff(gc[seg]) < -WRAP_DROP) + 1
    x_new = np.linspace(0, 100, N_PTS)
    out, times = [], []
    for a, b in zip(wraps[:-1], wraps[1:]):
        n = b - a
        if not (MIN_STRIDE_S * FS < n < MAX_STRIDE_S * FS):
            continue
        idx = seg[a:b]
        x_old = np.linspace(0, 100, n)
        out.append({k: np.interp(x_new, x_old, v[idx]) for k, v in sig.items()})
        times.append(n / FS)
    return out, times


def main():
    tm = find_treadmill(SUBJECT_DIR)
    subject = os.path.basename(os.path.normpath(SUBJECT_DIR))
    txt = osim_text(SUBJECT_DIR)
    mass, shank = subject_mass(txt), shank_length(txt)
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(tm, "ik", "*.mat")))
    acc = {}
    for f in files:
        cond = read_table(os.path.join(tm, "conditions", f))
        ik = read_table(os.path.join(tm, "ik", f))
        idt = read_table(os.path.join(tm, "id", f))
        jp = read_table(os.path.join(tm, "jp", f))
        gcl = read_table(os.path.join(tm, "gcLeft", f))
        t = ik["Header"]
        speed = np.interp(t, cond["Header"], cond["Speed"])
        sig = {k: ik[k] for k in KIN}
        sig.update({k: idt[k] for k in MOM})
        sig.update({k: fill_nan(jp[k]) for k in PWR})
        for spd, seg in plateaus(speed):
            st, tt = strides_for(seg, gcl["HeelStrike"], sig)
            if len(st) < MIN_STRIDES:
                continue
            acc[spd] = dict(trial=f, strides=st, times=tt)

    os.makedirs(OUT_DIR, exist_ok=True)
    pct = np.linspace(0, 100, N_PTS)
    curve_cols = ["speed_mps", "pct"]
    for c in CHANNELS:
        curve_cols += [c + "_mean", c + "_sd"]
    curve_rows, summary_rows = [], []
    for spd in sorted(acc):
        a = acc[spd]
        mean = {c: np.mean([s[c] for s in a["strides"]], axis=0) for c in CHANNELS}
        sd = {c: np.std([s[c] for s in a["strides"]], axis=0) for c in CHANNELS}
        for i in range(N_PTS):
            row = [spd, pct[i]]
            for c in CHANNELS:
                row += [mean[c][i], sd[c][i]]
            curve_rows.append(row)
        ang = mean["ankle_angle_l"]
        mom = mean["ankle_angle_l_moment"]
        pw = mean["ankle_angle_l_power"]
        vel = np.gradient(ang)
        summary_rows.append([
            spd, a["trial"], len(a["strides"]), np.mean(a["times"]), np.std(a["times"]),
            ang.max() - ang.min(), ang.min(), ang.max(),
            -mom.min(), pw.max(), pct[np.argmin(mom)], pct[np.argmin(vel)],
        ])

    np.savetxt(os.path.join(OUT_DIR, subject + "_stride_curves.csv"), np.array(curve_rows),
               delimiter=",", header=",".join(curve_cols), comments="", fmt="%.5f")
    head = ("speed_mps,trial,n_strides,stride_time_s,stride_time_sd_s,ankle_rom_deg,ankle_min_deg,"
            "ankle_max_deg,peak_pf_moment_Nm,peak_ankle_power_W,peak_moment_pct,fastest_pf_pct")
    with open(os.path.join(OUT_DIR, subject + "_summary.csv"), "w") as fh:
        fh.write(head + "\n")
        for r in summary_rows:
            fh.write(",".join(str(x) if isinstance(x, str) else ("%d" % x if isinstance(x, (int, np.integer)) else "%.4f" % x) for x in r) + "\n")
    with open(os.path.join(OUT_DIR, subject + "_meta.json"), "w") as fh:
        json.dump({"subject": subject, "mass_kg": mass, "shank_m": shank,
                   "thigh_m": None if shank is None else round(shank * THIGH_TO_SHANK, 4),
                   "thigh_note": "estimated as 0.88 x shank, used only to draw the animation", "fs_hz": FS,
                   "n_points_per_stride": N_PTS, "side": "left",
                   "angle_sign": "negative ankle angle = plantarflexion; negative ankle moment = plantarflexion",
                   "speeds_mps": sorted(acc)}, fh, indent=2)
    print(subject, "mass", mass, "speeds", len(acc), "->", OUT_DIR)


main()
