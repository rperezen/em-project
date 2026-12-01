"""Milestone 5 design recommendation: field needed, its cost, and the error bar.

Author(s): Daniel Perez
Criterion: at the steepest command (75 deg) the lesion proxy must stay at or
above 90 % of the lesion a perfectly aimed tip makes (seating depth = stroke).
Everything printed is COMPUTED.
"""
import json
import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from emlab import conduction as cd, steering as st, thermal as th, magnetostatics as ms
from emlab import plotting as P
from emlab.geometry import AblationSettings, Catheter, CoilPair, TipMagnet, seating_depth

cat = Catheter()
CMD = np.radians(75.0)
FRACTION = 0.90


def lesion(B, n, cmd=CMD, catheter=cat):
    d = float(seating_depth(st.angle_error(cmd, B, catheter)))
    return cd.solve(AblationSettings(depth=d, cells_per_tip_radius=n))["lesion_volume"] * 1e9


out = {}
for n in (12, 24):
    perfect = cd.solve(AblationSettings(depth=float(seating_depth(0.0)),
                                        cells_per_tip_radius=n))["lesion_volume"] * 1e9
    target = FRACTION * perfect
    Breq = brentq(lambda B: lesion(B, n) - target, 0.06, 0.30, xtol=1e-3)
    out[n] = dict(perfect=perfect, target=target, B=Breq)
    print(f"n={n}: perfect-aim lesion {perfect:.1f} mm^3, target {target:.1f}, B needed {Breq*1e3:.0f} mT")

# absolute-threshold variant, to show what the grid error bar does
L_abs = 330.0
for n, corr in ((12, 1.00), (12, 1.067)):
    B_abs = brentq(lambda B: corr * lesion(B, n) - L_abs, 0.03, 0.40, xtol=1e-3)
    print(f"absolute {L_abs:.0f} mm^3, 12-cell values x{corr:.3f}: B needed {B_abs*1e3:.0f} mT")
    out[f"abs_{corr}"] = B_abs

B_REC = 0.140
base = CoilPair()
b0 = np.linalg.norm(ms.coil_pair_field([[0, 0, 0]], base, 720)[0])
rec = CoilPair(current=base.current * B_REC / b0)
cost = dict(B=B_REC, I=rec.current, P=th.coil_dissipation(rec), F=th.force_between_coils(rec, 720),
            J=th.current_density(rec), R=th.coil_resistance(rec),
            flow10=th.coil_dissipation(rec) / (4186 * 10) * 60,
            h40=th.coil_dissipation(rec) / (th.convective_area(rec) * 40))
print(f"recommended {B_REC*1e3:.0f} mT: I {rec.current:.1f} A, P {cost['P']/1e3:.2f} kW/coil "
      f"({2*cost['P']/1e3:.2f} kW pair), V {rec.current*cost['R']:.1f} V/coil, F {cost['F']:.0f} N, "
      f"J {cost['J']/1e6:.2f} A/mm^2, water {cost['flow10']:.1f} L/min/coil @10 K, h for 40 K {cost['h40']:.0f}")
rows = []
for c in (15, 30, 45, 60, 75):
    err = st.angle_error(np.radians(c), B_REC, cat)
    d = float(seating_depth(err))
    o = cd.solve(AblationSettings(depth=d, cells_per_tip_radius=12))
    rows.append((c, np.degrees(err), d * 1e3, o["impedance"], o["fraction_myocardium"], o["lesion_volume"] * 1e9))
    print(f"  {c:3d} deg: error {np.degrees(err):5.1f} deg depth {d*1e3:.2f} mm Z {o['impedance']:.1f} "
          f"tissue {o['fraction_myocardium']*100:.1f} % lesion {o['lesion_volume']*1e9:.1f}")
cost["sweep"] = rows

# alternative: bigger magnet at the baseline field
scale = B_REC / b0
big = Catheter(magnet=TipMagnet(length=TipMagnet().length * scale))
L_big = lesion(b0, 12, catheter=big)
print(f"alternative: magnet length {big.magnet.length*1e3:.2f} mm at {b0*1e3:.1f} mT -> 75 deg lesion {L_big:.1f}")
cost["alt_len_mm"] = big.magnet.length * 1e3
cost["alt_lesion"] = L_big
out["rec"] = cost

# figure
Bs = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.24, 0.32])
L12 = np.array([lesion(B, 12) for B in Bs]); L24 = np.array([lesion(B, 24) for B in Bs])
out["curve"] = dict(B=Bs.tolist(), L12=L12.tolist(), L24=L24.tolist())
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.fill_between(Bs * 1e3, L12, L12 * 1.067, color=P.BLUE, alpha=0.15,
                label="12-cell to extrapolated (+6.7 %)")
ax.plot(Bs * 1e3, L12, "o-", color=P.BLUE, lw=2, label="12 cells / radius")
ax.plot(Bs * 1e3, L24, "s--", color=P.ORANGE, lw=1.6, label="24 cells / radius")
ax.axhline(out[12]["target"], color=P.BLUE, lw=1, ls=":")
ax.axhline(out[24]["target"], color=P.ORANGE, lw=1, ls=":")
ax.axvline(B_REC * 1e3, color=P.MUTED, lw=1.2)
ax.text(B_REC * 1e3 + 4, 372, f"recommended\n{B_REC*1e3:.0f} mT", fontsize=8.5, color=P.MUTED)
P.style(ax, "field at centre  (mT)", "lesion at 75$^\\circ$ command  (mm$^3$)",
        "(a)  lesion at the steepest command")
ax.legend(frameon=False, fontsize=8, loc="lower right")
bb = np.linspace(0.02, 0.32, 60)
Pk = th.coil_dissipation(base) * (bb / b0) ** 2 / 1e3
Fk = th.force_between_coils(base, 720) * (bb / b0) ** 2 / 1e3
ax = axes[1]
ax.plot(bb * 1e3, Pk, color=P.BLUE, lw=2, label="dissipation per coil (kW)")
ax.plot(bb * 1e3, Fk, color=P.GREEN, lw=2, label="attraction between coils (kN)")
ax.axvline(B_REC * 1e3, color=P.MUTED, lw=1.2)
ax.axvline(b0 * 1e3, color=P.MUTED, lw=1.0, ls="--")
ax.text(b0 * 1e3 + 3, 14, "baseline", fontsize=8.5, color=P.MUTED)
P.style(ax, "field at centre  (mT)", "kW  or  kN", "(b)  what the field costs (both $\\propto B^2$)")
ax.legend(frameon=False, fontsize=8.5)
P.save(fig, FIGDIR / "m5_recommendation.png")
(FIGDIR / "m5_recommendation.json").write_text(json.dumps(out, indent=1, default=float))
