"""Overlay: numbers card, live plots, captions. Pure drawing, no physics."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ASSETS, DEFAULT, H_TOT, H_VIEW, SLOW, SUBJECT, W_FULL, W_TOT

BG = (244, 245, 247)
INK = (24, 26, 31)
MUTED = (110, 114, 122)
RED = (214, 48, 39)
AMBER = (224, 148, 20)
GREEN = (40, 150, 90)
BLUE = (40, 96, 200)


def font(size, bold=False):
    return ImageFont.truetype(str(ASSETS / "fonts" / ("Inter-SemiBold.otf" if bold else "Inter-Regular.otf")), size)


def headroom_state(rpm, limit, tau):
    if tau < 1.0:
        return "—", MUTED
    h = limit - abs(rpm)
    return f"{h:+.0f} rpm", GREEN if h > 20 else (AMBER if h >= 0 else RED)


class Hud:
    def __init__(self, dyn, v, stride_s, P=DEFAULT):
        self.dyn, self.v, self.T, self.P = dyn, v, stride_s, P
        self.texts = []
        spec = dict(h1=(46, True), h2=(14, False), lab=(13, False), val=(15, True), tiny=(11, False), ttl=(12, True))
        self.fs = {k: font(s, b) for k, (s, b) in spec.items()}

    def txt(self, x, y, s, f, fill, anchor="la"):
        self.texts.append((x, y, s, f, fill, anchor))

    def panel(self, img, rect, title, series, ymin, ymax, p, ticks, refs=(), fills=(), legend=None):
        x0, y0, w, h = rect
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (222, 224, 229), 1)
        ml, mr, mt, mb = 44, 12, 14, 12
        pw, ph = w - ml - mr, h - mt - mb
        X_ = lambda q: x0 + ml + q * pw
        Y_ = lambda y: y0 + mt + (1 - (y - ymin) / (ymax - ymin)) * ph
        for tv in ticks:
            yy = int(Y_(tv))
            cv2.line(img, (x0 + ml, yy), (x0 + w - mr, yy), (236, 238, 241), 1)
            self.txt(x0 + ml - 6, yy, f"{tv:g}", self.fs["tiny"], MUTED, "rm")
        if ymin < 0 < ymax:
            cv2.line(img, (x0 + ml, int(Y_(0))), (x0 + w - mr, int(Y_(0))), (190, 194, 201), 1)
        for ys, col, fill in fills:
            n = len(ys)
            pts = np.array([[X_(i / n), Y_(y)] for i, y in enumerate(ys)] + [[X_((n - 1) / n), Y_(max(ymin, 0))], [X_(0), Y_(max(ymin, 0))]], np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [pts], fill)
            cv2.addWeighted(ov, 0.22, img, 0.78, 0, img)
        for ys, col, th, dash in series:
            n = len(ys)
            pts = np.array([[X_(i / n), Y_(np.clip(y, ymin, ymax))] for i, y in enumerate(ys)])
            if dash:
                for i in range(0, n - 1, 3):
                    cv2.line(img, tuple(pts[i].astype(int)), tuple(pts[min(i + 1, n - 1)].astype(int)), col, th, cv2.LINE_AA)
            else:
                cv2.polylines(img, [pts.astype(np.int32)], False, col, th, cv2.LINE_AA)
        for val, col in refs:
            yy = int(Y_(val))
            for xx in range(int(X_(0)), int(X_(1)), 8):
                cv2.line(img, (xx, yy), (xx + 4, yy), col, 1, cv2.LINE_AA)
        cx = int(X_(p))
        cv2.line(img, (cx, y0 + mt), (cx, y0 + mt + ph), (60, 64, 72), 1, cv2.LINE_AA)
        for ys, col, th, dash in series:
            if dash:
                continue
            val = np.interp(p, np.arange(len(ys) + 1) / len(ys), np.append(ys, ys[0]))
            cv2.circle(img, (cx, int(Y_(np.clip(val, ymin, ymax)))), 4, col, -1, cv2.LINE_AA)
        self.txt(x0, y0 - 18, title, self.fs["ttl"], INK)
        if legend:
            xx = x0 + w
            for lab, col in reversed(legend):
                self.txt(xx, y0 - 17, lab, self.fs["tiny"], col, "ra")
                xx -= int(self.fs["tiny"].getlength(lab)) + 12

    def compose(self, full, close, p, vals):
        d, P = self.dyn, self.P
        img = np.full((H_TOT, W_TOT, 3), BG, np.uint8)
        img[:H_VIEW, :W_FULL] = full
        img[:H_VIEW, W_FULL:] = close
        cv2.line(img, (W_FULL, 0), (W_FULL, H_VIEW), (214, 217, 223), 1)
        cv2.line(img, (0, H_VIEW), (W_TOT, H_VIEW), (214, 217, 223), 1)
        card = img[14:204, W_TOT - 262:W_TOT - 14].copy()
        img[14:204, W_TOT - 262:W_TOT - 14] = (card * 0.14 + 255 * 0.86).astype(np.uint8)
        cv2.rectangle(img, (W_TOT - 262, 14), (W_TOT - 14, 204), (222, 224, 229), 1)

        peak = P.assist_peak_nm
        top = max(float(np.ceil(peak * 1.2)), 1.0)
        self.panel(img, (24, H_VIEW + 36, 392, 100), "ASSIST TORQUE AT THE ANKLE", [(d["tau_a"], RED, 2, False)],
                   0, top, p, (0, round(peak / 2, 1), round(peak, 1)), fills=[(d["tau_a"], RED, (240, 120, 110))], legend=[("N·m", RED)])
        lo = float(np.floor(min(d["rpm"].min(), 0) / 50) * 50)
        hi = float(max(200, np.ceil(max(d["rpm"].max(), d["rpm_lim"].max()) / 50) * 50))
        self.panel(img, (444, H_VIEW + 36, 392, 100), "MOTOR SPEED VS ITS LIMIT",
                   [(d["rpm"], BLUE, 2, False), (d["rpm_lim"], RED, 1, True)], lo, hi, p, (lo, 0, hi / 2, hi),
                   legend=[("rpm", BLUE), ("limit", RED)])
        self.panel(img, (864, H_VIEW + 36, 392, 100), "MOTOR TORQUE VS ITS RATING", [(d["tau_m"], INK, 2, False)],
                   0, 8, p, (0, 2, 4, 6), refs=[(P.peak_nm, RED)], legend=[("N·m", INK), (f"{P.peak_nm:g} N·m peak", RED)])

        rows = [("Ankle angle", f"{vals['ang']:+.1f}°", INK),
                ("Assist torque", f"{vals['tau_a']:.1f} N·m", INK),
                ("Cable tension", f"{vals['T']:.0f} N", INK),
                ("Motor speed", f"{abs(vals['rpm']):.0f} rpm", INK),
                ("Speed headroom", vals["head_txt"], vals["head_col"]),
                ("Motor torque", f"{vals['tau_m']:.1f} N·m", RED if vals["tau_m"] > P.peak_nm else INK),
                ("Bus current", f"{vals['cur']:.1f} A", INK)]
        y = 26
        for lab, val, col in rows:
            self.txt(W_TOT - 248, y, lab, self.fs["lab"], MUTED)
            self.txt(W_TOT - 28, y - 1, val, self.fs["val"], col, "ra")
            y += 25

        self.txt(W_FULL - 20, 18, f"{self.v:.2f}", self.fs["h1"], INK, "ra")
        self.txt(W_FULL - 20, 70, "m/s walking", self.fs["h2"], MUTED, "ra")
        self.txt(W_FULL - 20, 94, f"stride {self.T:.2f} s", self.fs["h2"], MUTED, "ra")
        self.txt(W_FULL - 20, 118, f"{SLOW:g}× slow motion", self.fs["h2"], MUTED, "ra")
        self.txt(W_FULL + 18, 18, "SIMULATION", self.fs["ttl"], RED)
        self.txt(W_FULL + 18, 36, "Exoskeleton CAD driven by measured human gait", self.fs["tiny"], MUTED)
        caption = (f"Design simulation, not measured exoskeleton performance. Gait: subject {SUBJECT}, Camargo et al. 2021. "
                   + (f"{P.assist_pct:g}% of peak plantarflexion moment ({P.assist_peak_nm:.1f} N·m)" if P.assist_pct is not None else f"{P.assist_peak_nm:g} N·m") + " assist, " + f"{P.r_motor * 1000:.0f} mm motor pulley, {P.spring_k / 1000:g} N/mm series spring, {P.pack_v:g} V pack.")
        self.txt(24, H_TOT - 12, caption, self.fs["tiny"], MUTED, "lm")

        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        for x, y, s, f, fill, anc in self.texts:
            dr.text((x, y), s, font=f, fill=fill, anchor=anc)
        self.texts = []
        return np.asarray(pil)
