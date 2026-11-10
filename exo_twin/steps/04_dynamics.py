"""Step 4. Motor torque, speed, power and battery current over one stride. GUIDE.md sections 3 and 4."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CURVES_CSV, DEFAULT, OUTPUTS, SPEEDS, SUMMARY_CSV
from exo.cable import Cable
from exo.dynamics import run_stride
from exo.gait import load_curves, load_summary
from exo.plotting import six_panel

P = DEFAULT
curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
cab = Cable(P)
OUTPUTS.mkdir(parents=True, exist_ok=True)

head = f"{'m/s':>5} {'tension N':>10} {'motor N·m':>10} {'peak rpm':>9} {'headroom':>9} {'bus A':>6} {'avg W':>6} {'4 h Wh':>7} {'spring mm':>10}"
print(head)
for v in SPEEDS:
    d = run_stride(cab, curves[v]["ankle_angle_l_mean"], summary[v]["stride_time_s"], summary[v]["fastest_pf_pct"], P)
    s = d["summary"]
    print(f"{v:5.2f} {s['peak_tension_N']:10.0f} {s['peak_motor_Nm']:10.2f} {s['peak_rpm']:9.0f} {s['min_headroom_rpm']:9.0f} "
          f"{s['peak_bus_A']:6.2f} {s['avg_elec_W']:6.1f} {s['energy_4h_Wh']:7.0f} {s['spring_stretch_peak_mm']:10.1f}")
    six_panel(d, v, P, OUTPUTS / f"04_dynamics_{v:g}ms.png")
print("saved plots to", OUTPUTS)
print("Negative headroom means the motor would need to spin faster than it can at that torque.")
