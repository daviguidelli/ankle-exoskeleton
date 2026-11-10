"""Reading the reduced AB06 gait data. GUIDE.md section 1."""
import csv

import numpy as np


def load_curves(path):
    with open(path) as fh:
        rd = csv.reader(fh)
        head = next(rd)
        rows = np.array([[float(x) for x in r] for r in rd])
    col = {h: i for i, h in enumerate(head)}
    out = {}
    for spd in np.unique(rows[:, 0]):
        sel = rows[rows[:, 0] == spd]
        out[round(float(spd), 2)] = {h: sel[:, i] for h, i in col.items() if h != "speed_mps"}
    return out


def load_summary(path):
    with open(path) as fh:
        rd = csv.DictReader(fh)
        return {round(float(r["speed_mps"]), 2): {k: float(v) for k, v in r.items() if k != "trial"} for r in rd}
