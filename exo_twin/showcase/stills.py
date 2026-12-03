"""Still renders of the final CAD from eight views at neutral, push-off and dorsiflexion."""
import os, re, sys, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco, imageio.v2 as imageio
import scene as it7

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "showcase", "stills")
os.makedirs(OUT, exist_ok=True)
it7.P["spool_c"] = (-0.01, 97.8, 83.35)
R_SEC, Z_SEC = 55.0, 98.8


def his2w(x, y, z):
    return np.array([-x, z, y]) * 1e-3


f = lambda v: " ".join(f"{a:.6f}" for a in v)


def build():
    acc = it7.make_accessories()
    xml = it7.build_xml(it7.P, acc)
    a = np.arctan2(83.35, 0.01) - np.arccos((R_SEC - 20.0) / np.hypot(0.01, 83.35))
    S = his2w(R_SEC * np.cos(a), R_SEC * np.sin(a), Z_SEC)
    Pt = his2w(-0.01 + 20 * np.cos(a), 83.35 + 20 * np.sin(a), 97.8)
    cr = np.radians(-50)
    shank_extra = (f'<site name="mid" pos="{f((S + Pt) / 2)}" size="0.001" rgba="0 0 0 0"/>'
                   f'<site name="sec_side" pos="{f(his2w(90, -10, Z_SEC))}" size="0.001" rgba="0 0 0 0"/>')
    foot_extra = (f'<geom name="sec_wrap" type="cylinder" pos="0 {Z_SEC * 1e-3:.5f} 0" euler="1.5708 0 0" size="{R_SEC * 1e-3:.4f} 0.0015" rgba="0 0 0 0"/>'
                  f'<site name="crimp2" pos="{f(his2w(56.2 * np.cos(cr), 56.2 * np.sin(cr), Z_SEC))}" size="0.0016" rgba="0.75 0.75 0.78 1"/>')
    xml = xml.replace('<site name="tube_top"', shank_extra + '<site name="tube_top"', 1)
    xml = xml.replace('<geom name="post_wrap"', foot_extra + '<geom name="post_wrap"', 1)
    xml = re.sub(r'<site site="tube_top"/>\s*<site site="tube_bot"/>\s*<geom geom="post_wrap" sidesite="post_side"/>\s*<site site="crimp"/>',
                 '<site site="mid"/>\n      <geom geom="sec_wrap" sidesite="sec_side"/>\n      <site site="crimp2"/>', xml)
    xml = re.sub(r'<site name="crimp" pos="([^"]*)" size="[^"]*" rgba="[^"]*"/>', r'<site name="crimp_old" pos="\1" size="0.001" rgba="0 0 0 0"/>', xml)
    assert 'site="crimp2"' in xml
    return xml, np.degrees(a)


if __name__ == "__main__":
    xml, ta = build()
    open(os.path.join(OUT, "it7_final.xml"), "w").write(xml)
    tw = it7.Twin(xml)
    tw.L0 = tw.set(np.radians(21), 0.0)
    views = {
        "lateral": (-90, -4, 0.62, [0.04, 0.06, 0.09]),
        "rear_lateral": (-40, -12, 0.55, [0.0, 0.07, 0.07]),
        "rear": (0, -6, 0.55, [0.0, 0.06, 0.08]),
        "front_lateral": (-140, -14, 0.60, [0.03, 0.06, 0.08]),
        "medial": (90, -6, 0.62, [0.04, 0.05, 0.09]),
        "top": (-90, -55, 0.55, [0.02, 0.06, 0.05]),
        "closeup_sector": (-60, -6, 0.26, [-0.03, 0.09, 0.0]),
        "closeup_cable": (-70, 0, 0.30, [-0.02, 0.09, 0.05]),
    }
    r = mujoco.Renderer(tw.m, 900, 1200)
    for ank, tag in ((0.0, "neutral"), (-15.0, "pushoff"), (15.0, "dorsiflexed")):
        phi = tw.solve(np.radians(ank), 0.0); tw.set(np.radians(ank), phi)
        arm = abs(tw.J()[tw.da]) * 1e3
        for name, (az, el, dist, look) in views.items():
            if tag != "neutral" and not name.startswith(("lateral", "closeup", "rear_lateral")):
                continue
            c = mujoco.MjvCamera(); c.lookat[:] = look; c.distance = dist; c.azimuth = az; c.elevation = el
            r.update_scene(tw.d, c)
            imageio.imwrite(os.path.join(OUT, f"{tag}_{name}.png"), r.render())
        print(tag, "moment arm", round(arm, 1), "mm")
    print("tangent angle", round(ta, 1))
