"""Every number you may want to change lives here. Start with GUIDE.md, then edit and rerun any step.
Cable geometry comes from assets/geometry.json, which tools/prep_meshes.py measures from the CAD export."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"
SUBJECT = "AB06"
OUTPUTS_ROOT = ROOT / "outputs"
OUTPUTS = OUTPUTS_ROOT / SUBJECT

CURVES_CSV = DATA / f"{SUBJECT}_stride_curves.csv"
SUMMARY_CSV = DATA / f"{SUBJECT}_summary.csv"
META_JSON = DATA / f"{SUBJECT}_meta.json"

SPEEDS = (0.5, 1.2, 1.85)

GEOMETRY = json.load(open(ASSETS / "geometry.json"))

# Assist rule: a percentage of the subject's own peak plantarflexion moment at that speed.
# Start at ASSIST_PCT_MAX and step down until motor torque, battery current and motor speed all fit.
ASSIST_PCT_MAX = 15.0
ASSIST_PCT_STEP = 1.0
ASSIST_PCT_MIN = 1.0

# Foot contact: the treadmill touches this far below the lowest point of the CAD foot section
SOLE_CLEARANCE = 0.010


@dataclass(frozen=True)
class Params:
    # Cable geometry. Frame: origin on the ankle axis, x toward the heel, y up the shank. Metres.
    anchor_center: tuple = tuple(GEOMETRY.get("anchor_center", (0.058, -0.050)))  # old cable post on the foot (pre-sector CAD)
    r_anchor: float = GEOMETRY.get("r_anchor", 0.004)         # post radius where the cable wraps
    r_sector: float = GEOMETRY.get("r_sector")                # heel sector groove radius (cable centreline); None = no sector
    sector_crimp: float = np.radians(GEOMETRY.get("sector_crimp_deg", -50.0))  # crimp hole angle on the sector, rad
    motor_center: tuple = tuple(GEOMETRY["motor_center"])    # motor pulley axis, fixed on the shank
    r_motor: float = GEOMETRY["r_motor"]                      # motor pulley radius
    tube_top: tuple = tuple(GEOMETRY["tube_top"]) if "tube_top" in GEOMETRY else None    # cable enters the tube here
    tube_exit: tuple = tuple(GEOMETRY["tube_exit"]) if "tube_exit" in GEOMETRY else None  # cable leaves the shank here
    anchor_crimp: float = -np.pi / 2                          # where on the post the cable is crimped, rad
    motor_crimp: float = np.pi                                # same on the motor pulley, rad

    # Series spring between motor and cable
    spring_k: float = 25000.0                  # N/m (25 N/mm)

    # Assist profile: a Gaussian pulse in stride phase
    assist_peak_nm: float = 18.0               # peak torque at the ankle, N·m (steps 04-09 replace it with the assist rule)
    assist_pct: float = None                   # set by the assist rule, % of peak plantarflexion moment
    assist_sigma: float = 0.05                 # pulse width, fraction of stride
    assist_lead: float = 0.08                  # pulse peaks this fraction of a stride before fastest plantarflexion
    pretension_nm: float = 0.3                 # torque the motor holds to keep the cable taut, N·m

    # Motor (AK45-10) and battery
    pack_v: float = 22.2                       # 6S pack, V
    noload_rpm_24v: float = 180.0              # output rpm with no load at 24 V
    droop_rpm_per_nm: float = 13.125           # rpm lost per N·m of load
    loss_b: float = 1.26                       # copper loss coefficient, W per (N·m)^2
    noload_loss_w: float = 7.2                 # friction/iron loss at no-load speed, W
    electronics_w: float = 1.0                 # controller and encoder, W
    peak_nm: float = 7.0                       # motor peak torque rating, N·m
    bus_a_peak: float = 5.0                    # driver peak current rating, A

    @property
    def loss_c(self):
        return self.noload_loss_w / (self.noload_rpm_24v * 2 * np.pi / 60)


DEFAULT = Params()

# Leg model for the animation: lengths come from the subject's OpenSim model (thigh is estimated, see the meta file)
_meta = json.load(open(META_JSON)) if META_JSON.exists() else {}
L_THIGH = _meta.get("thigh_m") or 0.41
L_SHANK = _meta.get("shank_m") or 0.4655
FOLLOW = 0.6      # 0 = pelvis fixed, 1 = foot never slips on the belt

# Video layout
W_TOT, H_TOT, H_VIEW = 1280, 720, 560
W_FULL, W_CLOSE = 520, 760
FPS = 30
SLOW = 0.5
TARGET_SECONDS = 6.0
FULL_VIEW_M = 1.25
CLOSE_VIEW_M = 0.42
BELT_PITCH = 0.2
N_STRIPES = 14
CABLE_Z = GEOMETRY["cable_z"]
Z_CAM = -3.0
