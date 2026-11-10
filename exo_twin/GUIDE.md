# Guide: how the digital twin works

Read this next to the step scripts. Each section says which step shows it.

## 0. The whole thing in one picture

```
measured walking          assist we ask for          cable                 motor and battery
(ankle angle, timing) --> (18 N·m Gaussian pulse) --> lever arm turns   --> torque = tension x pulley radius
                                                      torque into tension   speed = how fast the cable pays out
                                                                            power -> battery current
```

Everything downstream of the gait data is arithmetic you can follow with a pencil. MuJoCo comes in at the very end to **draw** the result. Keep that split in mind: most of what you'll learn here is mechanics, and a smaller part is MuJoCo.

## 1. The gait data (step 2)

The data is from Camargo et al. 2021 (Georgia Tech): 22 people walking on a treadmill. We use one subject, **AB06** (78 kg), who walked at 32 speeds from 0.5 to 2.05 m/s.

For each speed we kept the **average stride**, stored as 101 points from 0 % (heel strike) to 100 % (next heel strike). Normalising to percent of stride means every speed has the same shape of data and only the stride time (1.55 s at 0.5 m/s, 0.89 s at 1.85 m/s) changes.

![gait](docs/02_gait.png)

Sign conventions, because they trip everyone:

- Ankle angle: **negative = plantarflexion** (toes pointing down, push-off). Positive = dorsiflexion.
- Ankle moment: negative = plantarflexion torque.
- The ankle peaks at about 125 to 175 N·m of plantarflexion moment. Our exoskeleton supplies 18 N·m of that, about 10 to 14 %.

Two moments in the stride matter for us:

- **Fastest plantarflexion** (between 53 % and 64 % of the stride depending on speed). The assist pulse is timed relative to this.
- **Toe-off** (about 59 to 68 %). The foot leaves the ground. We estimate it from where the ankle moment falls below 8 N·m.

## 2. The assist (dynamics.py, `assist_torque`)

We ask for a Gaussian pulse of ankle torque:

```
torque(phase) = 18 N·m * exp( -0.5 * ((phase - centre) / 0.05)^2 )
centre = (fastest plantarflexion) - 0.08 of a stride
```

So it peaks 8 % of a stride before the ankle plantarflexes fastest, and it is about 0.05 of a stride wide. Those two numbers are design choices, not measurements: `assist_lead` and `assist_sigma` in `config.py`.

## 3. The cable (step 3)

![cable](docs/03_cable_geometry.png)

The cable runs from a clamp on the **heel pulley** (rides with the foot) to a clamp on the **motor pulley** (fixed on the shank). When the ankle rotates, the heel pulley swings around the ankle axis and the cable path changes. Two things follow.

### Lever arm

The cable pulls along a straight line between the two pulleys. The ankle torque it makes is `tension x (shortest distance from the ankle axis to that line)`. That distance is the **lever arm** (blue line in the pictures). It is 77 mm when the ankle is plantarflexed 15°, 70 mm neutral, 62 mm dorsiflexed 15°.

So to deliver 18 N·m:

```
tension = ankle torque / lever arm        (about 257 N at neutral, 290 N at +15°)
```

This is why motor torque changes a little with speed. At the moment of peak assist, a slow walker is more dorsiflexed (short lever arm, more tension) than a fast walker. Step 4 prints it.

### Motor angle

The cable has a fixed length. As the ankle moves, the straight part and the wrapped part change, so the motor pulley has to turn to take up or pay out cable. `Cable.phi_taut(alpha)` returns the motor angle that keeps the cable taut at ankle angle `alpha`. This is the middle plot on the bottom row: about -75° to +70° as the ankle goes from -20° to +25°.

Lever arm and cable length are the same fact seen twice. If you move the ankle by a small angle, the cable length changes by `lever arm x that angle`. (The physics name is virtual work.) `cable_checks()` verifies this numerically and prints errors around 1e-11 m.

## 4. Motor, spring, battery (step 4)

![dynamics](docs/04_dynamics_1.2ms.png)

Going down the six panels at 1.2 m/s:

1. **Ankle angle**: measured data.
2. **Assist torque**: the pulse from section 2.
3. **Motor speed**: how fast the motor pulley must turn. It's the time derivative of the motor angle. The dashed line is the most the motor can do at that moment.
4. **Motor torque**: `tension x motor pulley radius` (21 mm). The AK45-10 is rated 7 N·m peak.
5. **Electrical power** and 6. **battery current**.

### The spring

The series spring sits between motor and cable. It stretches by `tension / k`, which is about 12 mm at 300 N with the 25 N/mm spring. The motor has to wind that extra amount, so:

```
motor angle = (angle to keep cable taut) + (spring stretch) / (pulley radius)
```

Effect on speed: while tension rises the motor has to spend speed stretching the spring. While tension falls the spring gives it back, so the motor can slow down. Step 8 shows the net effect is a sweet spot around 20 to 30 N/mm for this gait.

### The speed limit

A motor spins slower under load. We model the limit as a straight line:

```
max rpm = 180 * (pack voltage / 24) - 13.125 * motor torque
```

At 22.2 V and 6 N·m that's `166.5 - 79 = 88 rpm`. The dashed line in panel 3 dips right when the torque peaks: the motor is asked for the most torque at the moment its speed limit is lowest. That is the squeeze at 1.85 m/s: **headroom** (limit minus needed speed) goes to about -3 rpm.

### Power and current

```
mechanical power = motor torque x motor angular speed        (only counted when positive, no regeneration)
electrical power = mechanical + 1.26 * torque^2 + 0.38 * |speed| + 1 W
                   (copper loss)  (friction)      (electronics)
battery current  = electrical power / pack voltage
```

The 1.26 and 0.38 are fitted by eye to the motor's datasheet curves. Treat them as good to maybe ±20 %.

## 5. What the results say

- **Torque** is fine. Peak motor torque is 5.9 to 6.4 N·m, under the 7 N·m rating at every speed. It falls with speed because of the lever arm (section 3).
- **Speed** is the real limit. At 1.85 m/s the motor briefly touches its speed limit (-3 rpm of headroom).
- **Current** peaks at 3.0 to 3.4 A, under the 5 A driver rating. Average power is 8 to 12 W, so a 4 h shift needs 31 to 46 Wh.
- **Fixes for the speed squeeze**, from step 8 (headroom at 1.85 m/s):
  - motor pulley 21 mm → 23 mm: -3 → +7 rpm, but motor torque at 0.5 m/s goes 6.39 → 6.90 N·m (nearly at the 7 N·m limit). A bigger pulley trades speed for torque; 23 mm is about the ceiling.
  - pack voltage 22.2 V → 25.2 V: -3 → +19 rpm, no torque penalty. 25.2 V is a **full** 6S pack though, and 22.2 V is nominal. Near empty the pack sags to about 18 V, where headroom is -35 rpm. A fair design question is what voltage you must work at, not what the pack says on the label.
  - spring: already near its best.

## 6. MuJoCo

### What MuJoCo is

A physics engine. You describe a mechanism (bodies, joints, shapes, motors) and it solves the equations of motion step by step: apply forces, find accelerations, advance the clock by a tiny time step, repeat. Robotics people use it to simulate walking robots, hands, and exoskeletons.

### The four ideas to hold on to

- **Model** (`MjModel`): the fixed description. Masses, joint axes, shapes, actuators. Built from an XML text (that's what `xml = ...` is in step 5).
- **Data** (`MjData`): the state that changes. Joint angles `qpos`, speeds `qvel`, motor commands `ctrl`, the clock `time`.
- **Stepping**: `mujoco.mj_step(model, data)` advances one time step (2 ms in step 5). Put it in a loop to simulate.
- **Rendering**: a `Renderer` draws the current state to an image from a named camera.

### Step 5: real physics

A 1 kg "foot" on a hinge with a spring in the joint (stiffness 200 N·m/rad, ankle-like). Each time step we set the motor command to the assist torque and call `mj_step`. MuJoCo hands back the foot angle. The foot turns 5.2° at the peak. You can check by hand: 18 N·m / 200 N·m/rad = 0.09 rad = 5.2°. The pulse is slow enough that the foot barely accelerates, so the answer is just torque over stiffness.

![mujoco](docs/05_mujoco_basics.png)

### Step 6 and 7: MuJoCo as a camera only

In the full twin MuJoCo does **not** simulate anything. The leg is pushed through the measured angles. We use MuJoCo because it renders CAD meshes well.

- Every moving thing (leg segments, each CAD group, belt marks) is a **mocap body**: a body whose position we set ourselves each frame with `data.mocap_pos` and `data.mocap_quat`. Physics never moves it.
- `mj_forward` updates positions without advancing time, then the renderer draws.
- The cable is not a MuJoCo object. We read the path from `Cable.polyline` and draw it as short capsules with `mjv_connector`, then colour it redder as tension goes up.
- Cameras are **orthographic** so the CAD looks like a drawing, not a photo.

![frame](docs/06_frame_1.2ms_46pct.png)

Why this matters for your plans: if you want MuJoCo to *simulate* the leg with an exoskeleton (balance, ground contact, what the human has to do differently), that is a different project, and step 5 is its starting point. Right now it is not what the twin does.

## 7. The animation's leg (kinematics.py)

Three joint angles (hip, knee, ankle) plus pelvis tilt come straight from the data. Leg lengths come from the OpenSim model. Stacking the segments gives the foot position.

The data has no absolute position, so two things are made up to look right:

- **Height**: during stance the pelvis height is set so the real sole profile (taken from the CAD foot mesh) rests on the belt. During swing it follows measured pelvis height.
- **Fore-aft position**: on a treadmill the foot stays still relative to the belt in stance. The pelvis moves forward and back so the contact point keeps up with the belt. `FOLLOW = 0.6` in `config.py` blends full tracking (1.0) with a fixed pelvis (0.0); 0.6 limits both foot slip and pelvis surge.

## 8. What to trust and what not to

- **One subject.** AB06 is a single able-bodied person. A second subject walking differently moves lever-arm timing and everything after it. The plan is to run extremes by mass and height and take the worst case.
- **Motor model.** Speed limit and losses are fitted by eye to datasheet charts. Good for trends and comparisons, not for a guarantee.
- **Ideal cable and spring.** No stretch, friction, slack, or spring damping. Real cable friction would cost power.
- **Slow speeds.** At 0.5 to 0.7 m/s the ankle dorsiflexes to about 21°, past the +15° the design is meant to allow.
- **Stride lengths and leg lengths** in the animation are estimates. They affect how it looks, not the numbers in the dynamics.
- **Nothing here is validated against a built device.**

## 9. Exercises: predict, then run

Change one line in `config.py` (or the `PARAMETER` lines at the top of step 8), write down your guess, then run step 4 or 8.

1. **Assist 18 → 14 N·m.** What happens to cable tension, motor torque, motor speed? (Tension and torque are easy. Motor speed needs thought: what part of the speed comes from the spring?)
2. **Motor pulley radius 21 → 28 mm.** Torque and speed move in opposite directions. Which hits its limit first, and at which walking speed?
3. **Spring 25 → 1000 N/mm** (basically a rigid cable). Which speed gets worse? Why does the spring help during the part of the stride where tension is *falling*?
4. **Assist lead 0.08 → 0.0.** Where does the torque peak now fall relative to the fastest ankle motion? Does the motor speed squeeze move?
5. **Step 5:** stiffness 200 → 100. Predict the foot angle before you run it. Then halve the mass. Does the answer change? Why or why not?
6. **Open question:** at 1.85 m/s the ankle sweeps from dorsiflexion to plantarflexion in a fraction of a second. If you wanted to pick a motor for a 2.05 m/s walker, which of the three limits (torque, speed, current) moves most?

### Answers worth checking against

1. Tension and motor torque scale by 14/18: peak motor torque 4.97 / 4.74 / 4.61 N·m at 0.5 / 1.2 / 1.85 m/s. Motor speed does **not** drop. It rises slightly (peak 47 / 134 / 165 rpm, from 43 / 127 / 157) because a smaller spring stretch gives less back while tension falls. Headroom at 1.85 m/s goes from -3 to -6 rpm. Less assist does not fix a speed problem.
2. At 28 mm: headroom +25 rpm at 1.85 m/s, but torque is 8.1 N·m at 0.5 m/s. Torque fails first, at the slowest speed.
3. Rigid cable gives -16 rpm headroom at 1.2 m/s and -48 rpm at 1.85 m/s, against +26 and -3 with the spring.
5. 18 / 100 = 0.18 rad = 10.3°. Halving the mass changes nothing visible, because it's static: torque over stiffness. Make the pulse much faster to see inertia matter.

## Glossary

- **Plantarflexion / dorsiflexion**: pointing the foot down / pulling it up.
- **Stride**: heel strike to the next heel strike of the same foot.
- **Lever arm**: perpendicular distance from a pivot to the line a force acts along.
- **Headroom**: speed limit minus the speed you need. Negative means the motor can't keep up.
- **Mocap body** (MuJoCo): a body you position by hand instead of by physics.
- **qpos / qvel / ctrl**: MuJoCo's joint positions, joint velocities, motor commands.
