"""Step 6. One rendered frame of the digital twin. Edit SPEED and PHASE, rerun, open the PNG. GUIDE.md sections 6 and 7."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio

from config import CURVES_CSV, DEFAULT, OUTPUTS, SUMMARY_CSV
from exo.gait import load_curves, load_summary
from exo.video import Twin

SPEED = 1.2
PHASE = 0.46  # fraction of the stride: 0 heel strike, ~0.46 peak assist, ~0.6 toe-off

curves, summary = load_curves(CURVES_CSV), load_summary(SUMMARY_CSV)
twin = Twin(SPEED, curves, summary, DEFAULT)
frame = twin.frame_at_phase(PHASE)
OUTPUTS.mkdir(parents=True, exist_ok=True)
out = OUTPUTS / f"06_frame_{SPEED:g}ms_{int(PHASE * 100):02d}pct.png"
imageio.imwrite(out, frame)
print("saved", out)
