"""Step 1. Confirms the libraries import and MuJoCo can draw an image offscreen."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib

for name in ("numpy", "scipy", "matplotlib", "mujoco", "cv2", "imageio", "PIL", "trimesh"):
    mod = importlib.import_module(name)
    print(f"{name:12s} {getattr(mod, '__version__', 'ok')}")

import mujoco
import imageio_ffmpeg

print(f"{'ffmpeg':12s} {imageio_ffmpeg.get_ffmpeg_exe()}")

xml = """
<mujoco>
 <worldbody>
  <light pos="0 0 3"/>
  <geom type="sphere" size="0.2" rgba="0.8 0.3 0.2 1"/>
  <camera name="c" pos="0 -1 0.3" xyaxes="1 0 0 0 0.3 1"/>
 </worldbody>
</mujoco>"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 120, 160)
renderer.update_scene(data, camera="c")
img = renderer.render()
print("rendered test image:", img.shape, "mean pixel", round(float(img.mean()), 1))
print("All good. Go to step 2.")
