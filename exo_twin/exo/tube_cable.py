"""Cable that leaves the shank through the tube exit instead of straight off the motor pulley.

The free span runs from the post on the foot to the tube exit lip, which is fixed on the shank. Above the exit the
cable length to the spool is constant, so the spool angle only changes with the free span. Geometry uses the lip
radius; motor torque and speed use the motor pulley radius (cab.r2), so exo.dynamics works unchanged.
"""
import numpy as np

from config import DEFAULT
from exo.cable import rot


class TubeCable:
    def __init__(self, exit_xy, P=DEFAULT, r_lip=0.0015, r_spool=None, tube_top=None, wrap0=1.2):
        self.r1, self.rl = P.r_anchor, r_lip
        self.r2 = r_spool or P.r_motor
        self.h0 = np.asarray(P.anchor_center)
        self.mc = np.asarray(exit_xy)
        self.top = None if tube_top is None else np.asarray(tube_top)
        self.motor = np.asarray(P.motor_center)
        self.c1 = P.anchor_crimp
        self.wrap0 = wrap0
        self.L0 = self.free(0.0)

    def path(self, alpha):
        r1, rl = self.r1, self.rl
        H = rot(alpha) @ self.h0
        ch = self.c1 + alpha
        d = self.mc - H
        D = np.hypot(*d)
        beta = np.arctan2(d[1], d[0]) - np.arccos((r1 - rl) / D)
        n = np.array([np.cos(beta), np.sin(beta)])
        return dict(H=H, ch=ch, T1=H + r1 * n, T2=self.mc + rl * n, S=np.sqrt(D * D - (r1 - rl) ** 2),
                    wrap1=(beta - ch) % (2 * np.pi))

    def free(self, alpha):
        g = self.path(alpha)
        return self.r1 * g["wrap1"] + g["S"]

    def phi_taut(self, alpha):
        return (self.L0 - self.free(alpha)) / self.r2

    def lever(self, alpha):
        g = self.path(alpha)
        t = g["T2"] - g["T1"]
        t = t / np.hypot(*t)
        return g["T1"][0] * t[1] - g["T1"][1] * t[0]

    def polyline(self, alpha, phi, n_arc=24):
        g = self.path(alpha)
        a = np.linspace(g["ch"], g["ch"] + g["wrap1"], n_arc)
        pts = [g["H"] + self.r1 * np.array([np.cos(x), np.sin(x)]) for x in a]
        pts.append(self.mc)
        if self.top is not None:
            pts.append(self.top)
            d = self.top - self.motor
            D = np.hypot(*d)
            b = np.arctan2(d[1], d[0]) - np.arccos(self.r2 / D)
            w = self.wrap0 + phi
            a = np.linspace(b, b - w, int(n_arc * 3))
            pts += [self.motor + self.r2 * np.array([np.cos(x), np.sin(x)]) for x in a]
        return np.array(pts)
