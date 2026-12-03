# Ankle exoskeleton digital twin

A model of the cable-driven powered ankle exoskeleton (AK45-10 motor on the shank, cable wrapped and crimped on a post on the foot, series spring). It takes measured human walking data, works out what the motor, cable and battery have to do, and draws it with MuJoCo.

Built to be **read and poked at**, not just run.

## Start here

1. `SETUP.md` – install Python and VS Code on your Mac (about 15 minutes).
2. `GUIDE.md` – the physics and MuJoCo explained, in the order the steps use them.
3. Run the steps in `steps/` in order. Each one prints something and saves a picture to `outputs/AB06/` (one subfolder per subject; the subject is set by `SUBJECT` in `config.py`).

| Step | What it shows | Time |
|---|---|---|
| `01_check_install.py` | Everything is installed and MuJoCo can draw | seconds |
| `02_look_at_gait.py` | The measured human gait (ankle angle, moment, power) | seconds |
| `03_cable_geometry.py` | Why the lever arm changes with ankle angle | seconds |
| `04_dynamics.py` | Motor torque, speed, power, battery current | seconds |
| `05_mujoco_basics.py` | MuJoCo doing real physics on a toy ankle | seconds |
| `06_render_frame.py` | One frame of the twin at any point in the stride | ~20 s |
| `07_render_video.py` | The full animation at each speed | 1–2 min per speed |
| `08_what_if.py` | Change one design number, see every speed react | seconds |
| `09_compare_subjects.py` | Every subject in `data/` at every speed, with the worst case | seconds |

## Where things live

```
config.py        every number you might change (start here)
exo/cable.py     cable path, lever arm, motor angle
exo/dynamics.py  assist torque -> tension -> motor speed, torque, power, current
exo/gait.py      reads the gait data
exo/kinematics.py leg pose for the animation
exo/scene.py     the MuJoCo scene
exo/hud.py       numbers and live plots drawn over the video
exo/video.py     puts it all together
data/            AB06 gait data (one subject, 32 treadmill speeds)
assets/          CAD meshes, fonts
tools/           extract_gait.py (add a subject), prep_meshes.py (when the CAD changes)
```

## The habit that makes this useful

Before you rerun anything after changing a number in `config.py`, **write down what you expect to happen**. Then run it. Being wrong is where the learning is. `GUIDE.md` ends with exercises built for this.

## Honest limits

One able-bodied subject. The motor speed limit and loss model were read off the datasheet curves by eye. The animation is kinematic: the leg follows measured data, MuJoCo does not simulate it. See `GUIDE.md` section 8.

## Swapping in new CAD

1. Export the assembly from SolidWorks as STL, one file per part (Save As → STL → Options → untick "save all components in a single file"). Keep the part names (`FootSection`, `MotorCablePulley`, `Inner_Shaft`, `2Shaft`, ...).
2. `python tools/prep_meshes.py "<folder with the STLs>" assets`
3. It measures the ankle axis (shafts), the motor pulley centre and groove radius, the heel sector groove (or, on older CAD, the round cable post or the tube exit) and the foot bottom, and writes them to `assets/geometry.json`. `config.py` reads that file, so every step uses the new geometry. Check the printout, then rerun the steps and commit.

## Cable routing (Iteration 7 final: heel sector)

The cable runs from the motor pulley straight to `IT7_HeelSector`, a grooved arc bolted to the foot section and centred on the ankle axis, wraps its groove and is crimped at the hole at -50°. Because the groove is concentric with the ankle, the moment arm equals the groove radius (55 mm to the cable centreline) at every ankle angle. `exo/cable.py:make_cable` picks the model from `geometry.json`: `exo/sector_cable.py` when `r_sector` is present, `exo/tube_cable.py` for the earlier tube exit, the original post model otherwise. `steps/10_tube_exit.py` keeps the tube comparison that motivated the change (the 44 mm tube gave a 32 mm moment arm and about 11 N·m for AB06; the sector gives 55 mm and about 18 N·m with the same motor and pulley).

Known limit: the sector's upper end reaches the cable tangent at about +17.7° dorsiflexion. Above that the cable leaves over the sector's rounded tip, which the model does not represent, and several subjects reach 18-26° with assist tension already rising.

## Subject-specific assist

Assist is a percentage of each subject's own peak plantarflexion moment at each speed, set in `config.py` (`ASSIST_PCT_MAX = 15`). `exo/assist.py` starts at 15% and steps down 1% at a time until motor torque (7 N·m), battery current (5 A) and motor speed at 22.2 V all fit. Step 09 runs it for every subject in `data/`; steps 04, 06 and 07 use it for `SUBJECT`.

## Adding a subject

1. Download the subject's folder from the dataset (only the treadmill `ik`, `id`, `jp`, `gcLeft`, `conditions` folders and `osimxml` are needed).
2. `python tools/extract_gait.py <subject_folder> data` writes `<ID>_stride_curves.csv`, `<ID>_summary.csv` and `<ID>_meta.json` into `data/`.
3. `python steps/09_compare_subjects.py` picks the new subject up automatically. To animate or plot a single subject, set `SUBJECT` in `config.py` and check `SPEEDS` exist in that subject's summary file.

## Showcase videos

`showcase/` renders presentation videos in a styled MuJoCo scene (treadmill, leg, shoe, strap, cable as a tendon wrapping the heel sector): `python showcase/showcase.py` writes `outputs/showcase/AB06_1.2ms_with_graphs.mp4` and `AB06_1.2ms_clean.mp4`; `python showcase/stills.py` renders stills from eight views; `python showcase/exploded.py` renders the exploded-view animation. Its meshes come from `python showcase/prep_meshes.py <stl_folder> showcase/meshes` (ankle-axis frame, x forward, y lateral, z up). Numbers in the HUD come from the same `fit_assist` pipeline as the steps.
