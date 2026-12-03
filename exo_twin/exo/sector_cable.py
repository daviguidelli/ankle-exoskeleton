"""Cable wrapped on a heel sector centred on the ankle axis (Iteration 7 final).

The sector rides with the foot. The cable runs from the motor pulley straight to the sector rim, wraps the rim
groove and is crimped at sector_crimp on the foot. Because the rim is concentric with the ankle, the moment arm is
the groove radius at every ankle angle. Frame as everywhere: origin on the ankle axis, x toward the heel, y up.
"""
import numpy as np

from config import DEFAULT


class SectorCable:
    def __init__(self, P=DEFAULT, R=None, r_spool=None, crimp=None):
        self.R = R or P.r_sector
        self.r2 = r_spool or P.r_motor
        self.mc = np.asarray(P.motor_center)
        self.crimp = P.sector_crimp if crimp is None else crimp
        d = np.hypot(*self.mc)
        self.beta = np.arctan2(self.mc[1], self.mc[0]) - np.arccos((self.R - self.r2) / d)
        n = np.array([np.cos(self.beta), np.sin(self.beta)])
        self.T_sector, self.T_motor = self.R * n, self.mc + self.r2 * n
        self.span = float(np.hypot(*(self.T_motor - self.T_sector)))
        self.wrap0 = 1.2
        self.L0 = self.length(0.0, 0.0)

    def wrap_sector(self, alpha):
        return self.beta - (self.crimp + alpha)

    def length(self, alpha, phi):
        return self.R * self.wrap_sector(alpha) + self.span + self.r2 * (self.wrap0 + phi)

    def phi_taut(self, alpha):
        return self.R * alpha / self.r2

    def lever(self, alpha):
        return self.R

    def polyline(self, alpha, phi, n_arc=40):
        a = np.linspace(self.crimp + alpha, self.beta, n_arc)
        pts = [self.R * np.array([np.cos(x), np.sin(x)]) for x in a]
        b = np.linspace(self.beta, self.beta + self.wrap0 + phi, n_arc)
        pts += [self.mc + self.r2 * np.array([np.cos(x), np.sin(x)]) for x in b]
        return np.array(pts)


def sector_checks(cab, angles_deg=np.linspace(-25, 22, 95)):
    al = -np.radians(angles_deg)
    wraps = np.degrees([cab.wrap_sector(a) for a in al])
    drift = max(abs(cab.length(a, cab.phi_taut(a)) - cab.L0) for a in al)
    poly = max(abs(np.sum(np.hypot(*np.diff(cab.polyline(a, cab.phi_taut(a), 800), axis=0).T)) - cab.L0) for a in al[::10])
    return dict(min_wrap_deg=float(wraps.min()), max_wrap_deg=float(wraps.max()), length_drift_m=float(drift), polyline_err_m=float(poly))
