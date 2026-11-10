"""Cable between the heel pulley and the motor pulley. GUIDE.md section 3."""
import numpy as np

from config import DEFAULT


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Cable:
    def __init__(self, P=DEFAULT):
        self.r1, self.r2 = P.r_heel, P.r_motor
        self.h0 = np.asarray(P.heel_center)
        self.mc = np.asarray(P.motor_center)
        self.c1, self.c2 = P.heel_crimp, P.motor_crimp
        self.L0 = self.length(0.0, 0.0)

    def path(self, alpha):
        r1, r2 = self.r1, self.r2
        H = rot(alpha) @ self.h0
        ch = self.c1 + alpha
        Ph = H + r1 * np.array([np.cos(ch), np.sin(ch)])
        d = self.mc - H
        D = np.hypot(*d)
        beta = np.arctan2(d[1], d[0]) - np.arccos((r1 - r2) / D)
        wrap1 = beta - ch
        if wrap1 >= 0:
            n = np.array([np.cos(beta), np.sin(beta)])
            T1 = H + r1 * n
            T2 = self.mc + r2 * n
            S = np.sqrt(D * D - (r1 - r2) ** 2)
            return dict(H=H, Ph=Ph, T1=T1, T2=T2, S=S, wrap1=wrap1, ch=ch, beta2=beta)
        e = self.mc - Ph
        E = np.hypot(*e)
        b2 = np.arctan2(e[1], e[0]) - np.arccos(-r2 / E)
        n = np.array([np.cos(b2), np.sin(b2)])
        T2 = self.mc + r2 * n
        return dict(H=H, Ph=Ph, T1=Ph, T2=T2, S=np.sqrt(E * E - r2 * r2), wrap1=0.0, ch=ch, beta2=b2)

    def length(self, alpha, phi):
        g = self.path(alpha)
        w2 = (self.c2 + phi - g["beta2"]) % (2 * np.pi)
        return self.r1 * g["wrap1"] + g["S"] + self.r2 * w2

    def phi_taut(self, alpha):
        g = self.path(alpha)
        w2 = (self.L0 - self.r1 * g["wrap1"] - g["S"]) / self.r2
        return g["beta2"] + w2 - self.c2

    def lever(self, alpha):
        g = self.path(alpha)
        t = g["T2"] - g["T1"]
        t = t / np.hypot(*t)
        return g["T1"][0] * t[1] - g["T1"][1] * t[0]

    def polyline(self, alpha, phi, n_arc=24):
        g = self.path(alpha)
        pts = [g["Ph"]]
        if g["wrap1"] > 0:
            a = np.linspace(g["ch"], g["beta2"], n_arc)
            pts += [g["H"] + self.r1 * np.array([np.cos(x), np.sin(x)]) for x in a]
        pts.append(g["T2"])
        w2 = (self.c2 + phi - g["beta2"]) % (2 * np.pi)
        a = np.linspace(g["beta2"], g["beta2"] + w2, int(n_arc * 4))
        pts += [self.mc + self.r2 * np.array([np.cos(x), np.sin(x)]) for x in a]
        return np.array(pts)


def cable_checks(cab, a_lo=-0.45, a_hi=0.30, n=600):
    al = np.linspace(a_lo, a_hi, n)
    phi = np.array([cab.phi_taut(x) for x in al])
    drift = max(abs(cab.length(x, p) - cab.L0) for x, p in zip(al, phi))
    poly_err = []
    for x, p in zip(al[::20], phi[::20]):
        pl = cab.polyline(x, p, n_arc=400)
        poly_err.append(abs(np.sum(np.hypot(*np.diff(pl, axis=0).T)) - cab.L0))
    h = 1e-6
    vw = max(abs(cab.lever(x) + (cab.length(x + h, p) - cab.length(x - h, p)) / (2 * h)) for x, p in zip(al[::10], phi[::10]))
    lever = np.array([cab.lever(x) for x in al])
    return dict(length_drift_m=drift, polyline_vs_formula_m=max(poly_err), virtual_work_err_m=vw,
                lever_min_mm=lever.min() * 1e3, lever_max_mm=lever.max() * 1e3,
                phi_min_deg=np.degrees(phi.min()), phi_max_deg=np.degrees(phi.max()))
