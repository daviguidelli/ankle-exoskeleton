"""Every number you may want to change lives here. Start with GUIDE.md, then edit and rerun any step."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"
SUBJECT = "AB06"
OUTPUTS = ROOT / "outputs" / SUBJECT

CURVES_CSV = DATA / f"{SUBJECT}_stride_curves.csv"
SUMMARY_CSV = DATA / f"{SUBJECT}_speed_summary.csv"

SPEEDS = (0.5, 1.2, 1.85)


@dataclass(frozen=True)
class Params:
    # Cable geometry. Frame: origin on the ankle axis, x toward the heel, y up the shank. Metres.
    heel_center: tuple = (0.05715, -0.0381)   # heel pulley axis, rides with the foot
    motor_center: tuple = (0.03473, 0.07943)  # motor pulley axis, fixed on the shank
    r_heel: float = 0.021                      # heel pulley radius, m
    r_motor: float = 0.021                     # motor pulley radius, m
    heel_crimp: float = 0.0                    # angle on the heel pulley where the cable is clamped, rad
    motor_crimp: float = np.pi                 # same on the motor pulley, rad

    # Series spring between motor and cable
    spring_k: float = 25000.0                  # N/m (25 N/mm)

    # Assist profile: a Gaussian pulse in stride phase
    assist_peak_nm: float = 18.0               # peak torque at the ankle, N·m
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

# Leg model for the animation
L_THIGH = 0.41    # m, estimated
L_SHANK = 0.4655  # m, from the OpenSim model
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
CABLE_Z = 0.053
Z_CAM = -3.0
