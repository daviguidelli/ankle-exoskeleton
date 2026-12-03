"""Ties gait, cable, dynamics and the scene together into frames and videos. GUIDE.md sections 6 and 7."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from config import BELT_PITCH, DEFAULT, FPS, SLOW, TARGET_SECONDS
from exo.cable import make_cable
from exo.assist import fit_assist
from exo.dynamics import run_stride
from exo.hud import Hud, headroom_state
from exo.kinematics import build_cycle, chain, load_sole
from exo.scene import Scene


def at(arr, p):
    n = len(arr)
    x = np.arange(n + 1) / n
    return float(np.interp(p % 1.0, x, np.append(arr, arr[0])))


class Twin:
    def __init__(self, v, curves, summary, P=DEFAULT, scene=None, slow=SLOW, adaptive=True):
        self.v, self.P, self.slow = v, P, slow
        self.T = summary[v]["stride_time_s"]
        self.cab = make_cable(P)
        self.scene = scene or Scene(P)
        self.cyc = build_cycle(curves[v], v, self.T, load_sole())
        if adaptive:
            self.P, self.dyn, self.limit = fit_assist(self.cab, curves[v], summary[v], P)
        else:
            self.dyn, self.limit = run_stride(self.cab, curves[v]["ankle_angle_l_mean"], self.T, summary[v]["fastest_pf_pct"], P), None
        self.hud = Hud(self.dyn, v, self.T, self.P)

        n = len(self.cyc["p"])
        ankle_xy = np.array([chain(self.cyc["tilt"][i], self.cyc["hip"][i], self.cyc["knee"][i], self.cyc["ankle"][i],
                                   np.array([self.cyc["x_hip"][i], self.cyc["y_hip"][i]]))[4] for i in range(n)])
        self.cam_x = gaussian_filter1d(ankle_xy[:, 0], 8, mode="wrap") + 0.05
        self.cam_y = 0.5 * 0.17 + 0.5 * (gaussian_filter1d(ankle_xy[:, 1], 8, mode="wrap") + 0.075)

        self.n_strides = max(2, int(round(TARGET_SECONDS / (self.T / slow))))
        self.n_frames = int(round(self.n_strides * self.T / slow * FPS))
        stride_len = v * self.T * self.n_strides
        self.pitch = stride_len / round(stride_len / BELT_PITCH)
        self.t_min, self.t_span = self.dyn["tension"].min(), max(np.ptp(self.dyn["tension"]), 1e-6)

    def frame_at(self, t_real):
        p = (t_real / self.T) % 1.0
        c, d = self.cyc, self.dyn
        g = lambda arr: at(arr, p)
        hip_xy = np.array([g(c["x_hip"]), g(c["y_hip"])])
        ang = g(c["ankle"])
        phi_m, tension = g(d["phi_m"]), g(d["tension"])
        pose = self.scene.set_pose(hip_xy, g(c["tilt"]), g(c["hip"]), g(c["knee"]), ang, phi_m, -self.v * t_real, self.pitch)
        poly = self.cab.polyline(-np.radians(ang), phi_m)
        frac = float(np.clip((tension - self.t_min) / self.t_span, 0, 1))
        full, close = self.scene.render((-0.07, 0.55), (g(self.cam_x), g(self.cam_y)), pose["ankle"], pose["Rs"], poly, frac)
        rpm, lim, tau_m = g(d["rpm"]), g(d["rpm_lim"]), g(d["tau_m"])
        head_txt, head_col = headroom_state(rpm, lim, tau_m)
        vals = dict(ang=ang, tau_a=g(d["tau_a"]), T=tension, rpm=rpm, tau_m=tau_m, cur=g(d["cur"]),
                    head_txt=head_txt, head_col=head_col)
        return self.hud.compose(full, close, p, vals)

    def frame_at_phase(self, phase):
        return self.frame_at(phase * self.T)

    def write_video(self, path):
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(path), fps=FPS, codec="libx264", macro_block_size=1,
                                    output_params=["-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
        for k in range(self.n_frames):
            writer.append_data(self.frame_at(k / FPS * self.slow))
        writer.close()
