"""Step 10. Same assist rule and motor model as step 4, with the cable leaving through the tube exit.
Compares the IT7 tube (exit 13 mm below the ankle axis) with the shortened tube (exit 15 mm above)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from config import CURVES_CSV, DEFAULT, OUTPUTS, SPEEDS, SUMMARY_CSV
from exo.assist import fit_assist
from exo.cable import Cable
from exo.gait import load_curves, load_summary
from exo.tube_cable import TubeCable

P = DEFAULT
curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
OUTPUTS.mkdir(parents=True, exist_ok=True)
cases = {
    "tube 72 mm (exit -13 mm)": TubeCable((0.02868, -0.01324), P),
    "tube 44 mm (exit +15 mm)": TubeCable((0.02835, 0.01476), P),
}
print(f"{'case':26s} {'m/s':>5} {'lever mm':>14} {'assist':>13} {'ankle peak Nm':>14} {'tension N':>10} {'motor Nm':>9} {'peak rpm':>9} {'bus A':>6}")
for name, cab in cases.items():
    for v in SPEEDS:
        c = curves[v]
        al = np.radians(c["ankle_angle_l_mean"])
        lev = np.array([cab.lever(-a) for a in al]) * 1e3
        Pv, d, block = fit_assist(cab, c, summary[v], P)
        s = d["summary"]
        print(f"{name:26s} {v:5.2f} {lev.min():6.1f}-{lev.max():5.1f}  {Pv.assist_pct:4.0f}% {Pv.assist_peak_nm:5.1f}Nm {Pv.assist_peak_nm:14.1f} "
              f"{s['peak_tension_N']:10.0f} {s['peak_motor_Nm']:9.2f} {s['peak_rpm']:9.0f} {s['peak_bus_A']:6.2f}  limit: {block}")
