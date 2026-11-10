"""Step 5. MuJoCo as a physics engine: a foot on a hinge pushed by the assist torque. GUIDE.md section 6."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from config import DEFAULT, OUTPUTS
from exo.dynamics import assist_torque
from exo.plotting import BLUE, INK, INK2, RED, SURFACE, style_axes

P = DEFAULT
STRIDE_S = 1.05
FASTEST_PF_PCT = 57
FOOT_MASS_KG = 1.0
JOINT_STIFFNESS = 200.0
JOINT_DAMPING = 2.0

xml = f"""
<mujoco>
 <option timestep="0.002" gravity="0 0 0"/>
 <worldbody>
  <body name="foot" pos="0 0 0">
   <joint name="ankle" type="hinge" axis="0 0 1" stiffness="{JOINT_STIFFNESS}" damping="{JOINT_DAMPING}"/>
   <inertial pos="-0.07 0 0" mass="{FOOT_MASS_KG}" diaginertia="0.001 0.004 0.004"/>
   <geom type="box" pos="-0.07 0 0" size="0.1 0.04 0.015"/>
  </body>
 </worldbody>
 <actuator>
  <motor name="assist" joint="ankle" gear="1"/>
 </actuator>
</mujoco>"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
print("timestep", model.opt.timestep, "s | joints", model.njnt, "| actuators", model.nu, "| qpos size", model.nq)

steps = int(STRIDE_S / model.opt.timestep)
t = np.zeros(steps)
angle = np.zeros(steps)
torque = np.zeros(steps)
for i in range(steps):
    phase = i / steps
    data.ctrl[0] = -assist_torque(np.array([phase]), FASTEST_PF_PCT, P)[0]
    mujoco.mj_step(model, data)
    t[i], angle[i], torque[i] = data.time, np.degrees(data.qpos[0]), data.ctrl[0]

print(f"peak foot rotation under the pulse: {angle.min():.1f} degrees (negative = plantarflexion)")

fig, axs = plt.subplots(1, 2, figsize=(11, 4), dpi=130, facecolor=SURFACE)
style_axes(axs[0], "Torque command sent to the joint", "N·m (− plantarflexion)")
axs[0].plot(t, torque, color=RED, lw=2)
style_axes(axs[1], "Foot angle MuJoCo computed", "degrees")
axs[1].plot(t, angle, color=BLUE, lw=2)
for ax in axs:
    ax.set_xlabel("time, s", fontsize=9, color=INK2)
fig.suptitle("MuJoCo stepping physics: torque in, motion out", x=0.04, y=0.98, ha="left", fontsize=13, fontweight="semibold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93))
OUTPUTS.mkdir(parents=True, exist_ok=True)
out = OUTPUTS / "05_mujoco_basics.png"
fig.savefig(out, facecolor=SURFACE)
print("saved", out)
