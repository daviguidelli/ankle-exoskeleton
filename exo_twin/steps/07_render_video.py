"""Step 7. Full animation per speed, plus the signals as CSV and a summary JSON. Takes about 1 to 2 minutes per speed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from config import CURVES_CSV, DEFAULT, FPS, OUTPUTS, SLOW, SPEEDS, SUBJECT, SUMMARY_CSV
from exo.gait import load_curves, load_summary
from exo.video import Twin

COLUMNS = ["t", "p", "ankle_deg", "lever", "tension", "tau_a", "tau_m", "rpm", "rpm_lim", "p_mech", "p_elec", "cur", "phi_m"]

curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
OUTPUTS.mkdir(parents=True, exist_ok=True)
speeds = [float(a) for a in sys.argv[1:]] or SPEEDS

for v in speeds:
    twin = Twin(v, curves, summary, DEFAULT)
    name = f"{v:g}ms"
    print(f"rendering {v:g} m/s: {twin.n_frames} frames")
    twin.write_video(OUTPUTS / f"07_twin_{name}.mp4")
    np.savetxt(OUTPUTS / f"07_signals_{name}.csv", np.column_stack([twin.dyn[c] for c in COLUMNS]), delimiter=",",
               header=",".join(COLUMNS), comments="", fmt="%.5f")
    json.dump(dict(subject=SUBJECT, speed_mps=v, stride_s=twin.T, assist_pct=twin.P.assist_pct, assist_peak_Nm=twin.P.assist_peak_nm, limited_by=twin.limit, frames=twin.n_frames, fps=FPS, slow_motion=SLOW, **twin.dyn["summary"]),
              open(OUTPUTS / f"07_summary_{name}.json", "w"), indent=1)
    print("saved", OUTPUTS / f"07_twin_{name}.mp4")
