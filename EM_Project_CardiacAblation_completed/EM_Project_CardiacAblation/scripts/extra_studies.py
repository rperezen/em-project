"""Extra studies for the report (beyond the five milestone drivers).

Author(s): Daniel Perez

    python scripts/extra_studies.py          # all studies, writes figures/extra_*.png
    python scripts/extra_studies.py m4       # just one block

Every number printed here is COMPUTED by the emlab package.
"""

import sys
import json

import _bootstrap  # noqa: F401
from _bootstrap import FIGDIR

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk, ellipe

from emlab import constants as C
from emlab import magnetostatics as ms
from emlab import steering as st
from emlab import thermal as th
from emlab import conduction as cd
from emlab import plotting as P
from emlab.geometry import CoilPair, Catheter, TipMagnet, AblationSettings, seating_depth

WHICH = sys.argv[1] if len(sys.argv) > 1 else "all"
RESULTS = {}


def want(tag):
    return WHICH in ("all", tag)


# --------------------------------------------------------------------- M1
if want("m1"):
    print("=" * 70, "\nM1  segment convergence and worst-case error")
    a, I = 0.25, 10.0
    target = ms.on_axis_loop_bz(0.1, a, I)
    seg_rows = []
    for n in (24, 48, 96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576):
        mid, vec = ms.loop_segments(a, 0.0, n)
        B = ms.biot_savart([[0.0, 0.0, 0.1]], mid, vec, I)[0, 2]
        e = abs(B / target - 1.0)
        seg_rows.append((n, e))
        print(f"  {n:6d} segments   rel. error {e:.3e}")
    RESULTS["m1_segments"] = seg_rows

    coil = CoilPair()
    z = np.linspace(-0.6, 0.6, 601)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    worst = {}
    for n in (100, 200, 400, 720, 1440):
        num = ms.coil_pair_field(pts, coil, n_seg=n)[:, 2]
        ref = ms.on_axis_pair_bz(z, coil)
        worst[n] = float(np.max(np.abs(num / ref - 1.0)))
        print(f"  pair, {n:5d} seg/coil: worst on-axis rel. error over |z|<=600 mm = {worst[n]:.2e}")
    RESULTS["m1_pair_worst"] = worst

    # uniformity: axis, mid-plane, cube; and against centre value
    zz = np.linspace(-0.05, 0.05, 101)
    ax_pts = np.stack([0 * zz, 0 * zz, zz], axis=1)
    mag_ax = np.linalg.norm(ms.coil_pair_field(ax_pts, coil, 720), axis=1)
    rad_pts = np.stack([zz, 0 * zz, 0 * zz], axis=1)
    mag_rad = np.linalg.norm(ms.coil_pair_field(rad_pts, coil, 720), axis=1)
    cube = ms.working_volume_points(0.05, 11)
    mag_cube = np.linalg.norm(ms.coil_pair_field(cube, coil, 720), axis=1)
    b0 = np.linalg.norm(ms.coil_pair_field([[0, 0, 0]], coil, 720)[0])
    u = {"axis": ms.uniformity(mag_ax, b0), "radial": ms.uniformity(mag_rad, b0),
         "cube": ms.uniformity(mag_cube, b0),
         "cube_min_mT": float(mag_cube.min() * 1e3), "cube_max_mT": float(mag_cube.max() * 1e3),
         "B0_mT": float(b0 * 1e3)}
    print(f"  B0 = {b0*1e3:.3f} mT; uniformity (vs centre): axis {u['axis']*100:.4f} %, "
          f"radial {u['radial']*100:.4f} %, 11^3 cube {u['cube']*100:.4f} % "
          f"({u['cube_min_mT']:.3f} .. {u['cube_max_mT']:.3f} mT)")
    RESULTS["m1_uniformity"] = u

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    n_arr = np.array([r[0] for r in seg_rows]); e_arr = np.array([r[1] for r in seg_rows])
    ax.loglog(n_arr, e_arr, "o-", color=P.BLUE, lw=2, label="computed")
    ax.loglog(n_arr, e_arr[0] * (n_arr[0] / n_arr) ** 2, "--", color=P.MUTED, lw=1.3,
              label="slope $-2$ reference")
    P.style(ax, "segments per loop", "relative error vs Eq. (5.34)",
            "Segment convergence (z = 100 mm)")
    ax.legend(frameon=False, fontsize=9)
    P.save(fig, FIGDIR / "extra_m1_segments.png")

# --------------------------------------------------------------------- M2
if want("m2"):
    print("=" * 70, "\nM2  what to change to reach the commanded angle")
    cat = Catheter()
    m = cat.magnet.moment_magnitude
    k = cat.shaft_stiffness
    cmd = np.radians(60.0)
    # ratio rho = m B / k needed to reach theta for a command cmd:
    #   k theta = m B sin(cmd - theta)  ->  rho = theta / sin(cmd - theta)
    rows = []
    for target_err_deg in (30.0, 10.0, 5.0):
        theta = cmd - np.radians(target_err_deg)
        rho = theta / np.sin(cmd - theta)
        B_need = rho * k / m
        V_need = rho * k / (cat.magnet.magnetisation * 0.0796)
        k_need = m * 0.0796 / rho
        rows.append(dict(err=target_err_deg, rho=rho, B_mT=B_need * 1e3,
                         vol_mm3=V_need * 1e9, k_mNm=k_need * 1e3))
        print(f"  60 deg cmd, error <= {target_err_deg:4.1f} deg: need mB/k = {rho:5.2f} -> "
              f"B = {B_need*1e3:6.0f} mT, or magnet volume {V_need*1e9:6.1f} mm^3 "
              f"(baseline {cat.magnet.volume*1e9:.1f}), or k = {k_need*1e3:.3f} mN.m/rad")
    RESULTS["m2_requirements"] = rows
    RESULTS["m2_baseline"] = dict(m=m, k=k, mB=m * 0.0796, rho=m * 0.0796 / k)

# --------------------------------------------------------------------- M3
if want("m3"):
    print("=" * 70, "\nM3  wire-gauge trade study and cooling")
    base = CoilPair()
    A_bund = base.turns * base.wire_area      # winding window fixed at baseline
    rows = []
    for area_mm2 in (40, 81, 162, 324, 648):
        area = area_mm2 * 1e-6
        # Option A: keep the same N and I (same field), fatter/thinner copper
        cA = CoilPair(wire_area=area)
        # Option B: keep the winding window (N*A const) and the field (N*I const)
        N = int(round(A_bund / area))
        cB = CoilPair(turns=N, current=base.ampere_turns / N, wire_area=area)
        RB = th.coil_resistance(cB)
        rows.append(dict(area_mm2=area_mm2,
                         A_P_kW=th.coil_dissipation(cA) / 1e3,
                         A_J=th.current_density(cA) / 1e6,
                         A_dT=th.temperature_rise(cA),
                         A_mass_kg=8960 * cA.wire_length * area,
                         B_N=N, B_I=cB.current, B_R=RB, B_V=cB.current * RB,
                         B_P_kW=th.coil_dissipation(cB) / 1e3,
                         B_J=th.current_density(cB) / 1e6))
    print("  A: fixed N=155, I=200 A")
    print("   area(mm2)  P(kW)   J(A/mm2)   dT_free(K)  Cu mass(kg)")
    for r in rows:
        print(f"   {r['area_mm2']:6d}   {r['A_P_kW']:6.2f}   {r['A_J']:6.2f}     {r['A_dT']:7.0f}"
              f"      {r['A_mass_kg']:6.1f}")
    print("  B: fixed winding window N*A and fixed NI (same field)")
    print("   area(mm2)   N     I(A)     R(ohm)    V(V)    P(kW)   J(A/mm2)")
    for r in rows:
        print(f"   {r['area_mm2']:6d}  {r['B_N']:4d}  {r['B_I']:7.1f}  {r['B_R']:8.4f}  "
              f"{r['B_V']:7.2f}  {r['B_P_kW']:6.3f}  {r['B_J']:6.2f}")
    RESULTS["m3_trade"] = rows

    P0 = th.coil_dissipation(base)
    A_s = th.convective_area(base)
    h_need = {dT: P0 / (A_s * dT) for dT in (40.0, 60.0)}
    # water cooling: P = mdot c dT_water
    flow = {dTw: P0 / (4186.0 * dTw) * 60.0 for dTw in (5.0, 10.0)}  # L/min (1 kg = 1 L)
    # copper resistivity rises with temperature: alpha = 0.00393 /K
    hot = {T: P0 * (1 + 0.00393 * (T - 20.0)) for T in (60.0, 80.0)}
    RESULTS["m3_cooling"] = dict(P_W=P0, A_m2=A_s, dT_free=th.temperature_rise(base),
                                 h_need=h_need, flow_Lmin=flow, P_hot=hot,
                                 R=th.coil_resistance(base), V=base.current * th.coil_resistance(base),
                                 F=th.force_between_coils(base, 720))
    print(f"  surface area {A_s:.3f} m^2; to hold dT=40 K need h = {h_need[40.0]:.1f} W/m^2K, "
          f"dT=60 K need h = {h_need[60.0]:.1f}")
    print(f"  water flow per coil: {flow[10.0]:.2f} L/min for 10 K rise, {flow[5.0]:.2f} L/min for 5 K")
    print(f"  P at 60 C winding: {hot[60.0]:.0f} W, at 80 C: {hot[80.0]:.0f} W")

    # filament check of the coil force against the parallel-wire limit
    F = th.force_between_coils(base, 720)
    Fpl = th.force_per_length_parallel_wires(base.ampere_turns, base.ampere_turns,
                                             base.separation) * 2 * np.pi * base.radius
    print(f"  coil force {F:.1f} N vs parallel-wire estimate (2 pi a) mu0 (NI)^2/(2 pi d) = {Fpl:.1f} N")
    RESULTS["m3_force_compare"] = dict(F=F, F_parallel=Fpl)

    # Bonus: inductance and slew voltage
    a, d, N = base.radius, base.separation, base.turns
    c_side = np.sqrt(N * base.wire_area)
    gmd = 0.447049 * c_side                     # GMD of a square section
    L_self = C.MU0 * N ** 2 * a * (np.log(8 * a / gmd) - 2.0)
    k2 = 4 * a * a / (4 * a * a + d * d)
    kk = np.sqrt(k2)
    M_mut = C.MU0 * N ** 2 * a * ((2 / kk - kk) * ellipk(k2) - (2 / kk) * ellipe(k2))
    L_tot = 2 * L_self + 2 * M_mut
    R_tot = 2 * th.coil_resistance(base)
    dIdt = base.current / 0.1
    V_slew = L_tot * dIdt + base.current * R_tot
    RESULTS["bonus_inductance"] = dict(c=c_side, gmd=gmd, L_self=L_self, M=M_mut,
                                       L_tot=L_tot, R_tot=R_tot, dIdt=dIdt,
                                       V_L=L_tot * dIdt, V_R=base.current * R_tot,
                                       V_slew=V_slew, tau=L_tot / R_tot)
    print(f"  BONUS: L_self = {L_self*1e3:.2f} mH, M = {M_mut*1e3:.2f} mH, series L = {L_tot*1e3:.2f} mH, "
          f"tau = L/R = {L_tot/R_tot:.2f} s;  slew 0->200 A in 100 ms needs "
          f"{L_tot*dIdt:.0f} V + {base.current*R_tot:.1f} V = {V_slew:.0f} V")

# --------------------------------------------------------------------- M4
if want("m4"):
    print("=" * 70, "\nM4  refinement study (Z and lesion), arithmetic mean, rho = 1 check")
    s0 = AblationSettings(depth=2.0e-3)
    closed = cd.analytic_resistance(s0, True)
    ref_rows = []
    for n in (6, 8, 12, 16, 24, 32, 48):
        s = AblationSettings(depth=2.0e-3, cells_per_tip_radius=n)
        o = cd.solve(s)
        p_r, p_z = cd.face_powers(o["v"], o["sigma"], o["grid"])
        Z_net = s.voltage ** 2 / (p_r.sum() + p_z.sum())   # every face, nothing blanked
        ref_rows.append(dict(n=n, h_mm=s.cell_size * 1e3, Z=o["impedance"], Z_net=Z_net,
                             err_net=Z_net / closed - 1,
                             err=o["impedance"] / closed - 1, frac=o["fraction_myocardium"],
                             lesion=o["lesion_volume"] * 1e9))
        print(f"  n={n:3d} h={s.cell_size*1e3:.4f} mm  Z={o['impedance']:.3f}  err={ref_rows[-1]['err']*100:6.3f} %"
              f"  frac={o['fraction_myocardium']*100:.2f} %  lesion={o['lesion_volume']*1e9:.1f} mm^3"
              f"  | Z_net={Z_net:.3f} err_net={(Z_net/closed-1)*100:6.3f} %")
    hs = np.array([r["h_mm"] for r in ref_rows]); Zs = np.array([r["Z"] for r in ref_rows])
    Ls = np.array([r["lesion"] for r in ref_rows])
    # least-squares first-order fits  Z = Z0 + c h ; L = L0 + c h  over the finest 4 grids
    pZ = np.polyfit(hs[-4:], Zs[-4:], 1); pL = np.polyfit(hs[-4:], Ls[-4:], 1)
    # observed order from the 12/24/48 triplet
    def order(x1, x2, x4):
        return np.log(abs((x1 - x2) / (x2 - x4))) / np.log(2.0)
    i12, i24, i48 = [ [r["n"] for r in ref_rows].index(n) for n in (12, 24, 48)]
    pZord = order(Zs[i12], Zs[i24], Zs[i48]); pLord = order(Ls[i12], Ls[i24], Ls[i48])
    RESULTS["m4_refine"] = dict(closed=closed, rows=ref_rows, Z0_fit=pZ[1], L0_fit=pL[1],
                                pZ=pZord, pL=pLord,
                                Z_rich=2 * Zs[i24] - Zs[i12],
                                L_rich=2 * Ls[i24] - Ls[i12],
                                Z_rich48=2 * Zs[i48] - Zs[i24],
                                L_rich48=2 * Ls[i48] - Ls[i24])
    print(f"  observed order (12/24/48): Z p = {pZord:.2f}, lesion p = {pLord:.2f}")
    print(f"  linear fit h->0:  Z0 = {pZ[1]:.2f} ohm (closed {closed:.2f}),  lesion0 = {pL[1]:.1f} mm^3")
    print(f"  Richardson 24/48: Z = {2*Zs[i48]-Zs[i24]:.2f}, lesion = {2*Ls[i48]-Ls[i24]:.1f}")

    # lesion error at 12 cells across depths: compare n=12 with n=24 and n=48
    depth_rows = []
    for dmm in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        vals = {}
        for n in (12, 24, 48):
            o = cd.solve(AblationSettings(depth=dmm * 1e-3, cells_per_tip_radius=n))
            vals[n] = (o["impedance"], o["fraction_myocardium"], o["lesion_volume"] * 1e9)
        Lr = 2 * vals[48][2] - vals[24][2]
        Zr = 2 * vals[48][0] - vals[24][0]
        depth_rows.append(dict(depth=dmm, Z12=vals[12][0], Z24=vals[24][0], Z48=vals[48][0], Zr=Zr,
                               f12=vals[12][1], f48=vals[48][1],
                               L12=vals[12][2], L24=vals[24][2], L48=vals[48][2], Lr=Lr,
                               Lerr12=vals[12][2] / Lr - 1, Zerr12=vals[12][0] / Zr - 1))
        print(f"  depth {dmm:3.1f} mm: Z12 {vals[12][0]:.2f} Z48 {vals[48][0]:.2f} Zext {Zr:.2f} | "
              f"L12 {vals[12][2]:.1f} L24 {vals[24][2]:.1f} L48 {vals[48][2]:.1f} Lext {Lr:.1f} "
              f"-> L12 error {(vals[12][2]/Lr-1)*100:+.1f} %, Z12 error {(vals[12][0]/Zr-1)*100:+.1f} %")
    RESULTS["m4_depth_refine"] = depth_rows

    # arithmetic vs harmonic face mean
    am_rows = []
    for dmm in (0.0, 1.0, 2.0, 3.0, 4.0):
        row = {"depth": dmm}
        for rule in ("harmonic", "arithmetic"):
            cd.FACE_MEAN = rule
            o = cd.solve(AblationSettings(depth=dmm * 1e-3, cells_per_tip_radius=12))
            row[rule] = (o["impedance"], o["fraction_myocardium"], o["lesion_volume"] * 1e9)
        cd.FACE_MEAN = "harmonic"
        am_rows.append(row)
        h, a_ = row["harmonic"], row["arithmetic"]
        print(f"  depth {dmm:.0f} mm  harmonic Z {h[0]:.3f} f {h[1]*100:.2f} L {h[2]:.1f} | "
              f"arithmetic Z {a_[0]:.3f} f {a_[1]*100:.2f} L {a_[2]:.1f}")
    # high-contrast test: does the face rule matter when sigma jumps by 13x?
    hc_rows = []
    for dmm in (0.0, 4.0):
        row = {"depth": dmm}
        for rule, n in (("harmonic", 12), ("arithmetic", 12), ("harmonic", 48), ("arithmetic", 48)):
            cd.FACE_MEAN = rule
            o = cd.solve(AblationSettings(depth=dmm * 1e-3, sigma_myocardium=0.054,
                                          cells_per_tip_radius=n))
            row[f"{rule}{n}"] = (o["impedance"], o["fraction_myocardium"])
        cd.FACE_MEAN = "harmonic"
        hc_rows.append(row)
        print(f"  contrast 13x depth {dmm:.0f} mm: " + "  ".join(
            f"{k}: Z {v[0]:.2f} f {v[1]*100:.2f}%" for k, v in row.items() if k != "depth"))
    RESULTS["m4_contrast"] = hc_rows
    RESULTS["m4_arith"] = am_rows

    # single-medium check rho=1
    s1 = AblationSettings(depth=0.0, sigma_myocardium=0.70)
    sm_rows = []
    for n in (6, 12, 24):
        s1 = AblationSettings(depth=0.0, sigma_myocardium=0.70, cells_per_tip_radius=n)
        o = cd.solve(s1)
        an = cd.analytic_resistance(s1, straddling=False)
        sm_rows.append(dict(n=n, Z=o["impedance"], closed=an, err=o["impedance"] / an - 1))
        print(f"  uniform blood, n={n}: Z={o['impedance']:.2f} closed {an:.2f} err {(o['impedance']/an-1)*100:.2f} %")
    RESULTS["m4_single"] = sm_rows

    # figure: refinement
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    errs = np.array([r["err"] for r in ref_rows])
    axes[0].loglog(hs, errs * 100, "o-", color=P.BLUE, lw=2, label="computed")
    axes[0].loglog(hs, errs[2] * 100 * hs / hs[2], "--", color=P.MUTED, lw=1.3, label="slope 1")
    P.style(axes[0], "cell size h (mm)", "impedance error vs closed form (%)",
            "(a) staircase error is first order")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(hs, Ls, "o-", color=P.GREEN, lw=2, label="computed")
    hh = np.linspace(0, hs.max(), 50)
    axes[1].plot(hh, np.polyval(pL, hh), "--", color=P.MUTED, lw=1.3, label="linear fit, finest 4")
    P.style(axes[1], "cell size h (mm)", "lesion volume (mm$^3$)",
            "(b) lesion proxy at hemisphere contact")
    axes[1].legend(frameon=False, fontsize=9)
    P.save(fig, FIGDIR / "extra_m4_refinement.png")

# --------------------------------------------------------------------- M5
if want("m5"):
    print("=" * 70, "\nM5  field requirement sweep")
    cat = Catheter()
    cmd_max = np.radians(75.0)
    # lesion as a function of seating depth on the 12-cell grid, finely sampled once
    depths = np.linspace(0.0, 1.66e-3, 23)
    L12 = np.array([cd.solve(AblationSettings(depth=float(d), cells_per_tip_radius=12))["lesion_volume"] * 1e9
                    for d in depths])
    Ls = np.array([cd.solve(AblationSettings(depth=float(d), cells_per_tip_radius=24))["lesion_volume"] * 1e9
                   for d in depths])
    RESULTS["m5_lesion_vs_depth"] = dict(depth_mm=(depths * 1e3).tolist(), L12=L12.tolist(), L24=Ls.tolist())
    for d, a12, a24 in zip(depths, L12, Ls):
        print(f"  depth {d*1e3:5.3f} mm  L12 {a12:6.1f}  L24 {a24:6.1f}  ratio {a12/a24:.3f}")

    Bs = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.24, 0.32])
    rows = []
    for B in Bs:
        err = st.angle_error(cmd_max, B, cat)
        dep = float(seating_depth(err))
        o12 = cd.solve(AblationSettings(depth=dep, cells_per_tip_radius=12))
        o24 = cd.solve(AblationSettings(depth=dep, cells_per_tip_radius=24))
        rows.append(dict(B_mT=B * 1e3, err_deg=np.degrees(err), depth_mm=dep * 1e3,
                         L12=o12["lesion_volume"] * 1e9, L24=o24["lesion_volume"] * 1e9,
                         Z12=o12["impedance"], f12=o12["fraction_myocardium"]))
        print(f"  B {B*1e3:5.0f} mT: 75 deg error {np.degrees(err):5.1f} deg, depth {dep*1e3:.3f} mm, "
              f"L12 {rows[-1]['L12']:.1f}, L24 {rows[-1]['L24']:.1f}")
    RESULTS["m5_sweep"] = rows
    # perfect aim reference
    dmax = float(seating_depth(0.0))
    o = cd.solve(AblationSettings(depth=dmax, cells_per_tip_radius=12))
    o24 = cd.solve(AblationSettings(depth=dmax, cells_per_tip_radius=24))
    RESULTS["m5_perfect"] = dict(depth_mm=dmax * 1e3, L12=o["lesion_volume"] * 1e9,
                                 L24=o24["lesion_volume"] * 1e9, Z12=o["impedance"])
    print(f"  perfect aim: depth {dmax*1e3:.2f} mm lesion {o['lesion_volume']*1e9:.1f} (12) "
          f"{o24['lesion_volume']*1e9:.1f} (24)")

    # cost of each field, scaled from the baseline
    base = CoilPair()
    b0 = np.linalg.norm(ms.coil_pair_field([[0, 0, 0]], base, 720)[0])
    cost = []
    for B in (0.040, 0.080, 0.100, 0.120, 0.160):
        c = CoilPair(current=base.current * B / b0)
        cost.append(dict(B_mT=B * 1e3, I=c.current, P_kW=th.coil_dissipation(c) / 1e3,
                         F_N=th.force_between_coils(c, 720), J=th.current_density(c) / 1e6,
                         dT_free=th.temperature_rise(c),
                         flow10=th.coil_dissipation(c) / (4186 * 10) * 60))
        print(f"  {B*1e3:5.0f} mT: I = {c.current:6.1f} A  P = {cost[-1]['P_kW']:.2f} kW/coil  "
              f"F = {cost[-1]['F_N']:.0f} N  J = {cost[-1]['J']:.2f} A/mm^2  water {cost[-1]['flow10']:.1f} L/min")
    RESULTS["m5_cost"] = cost

    # field required vs commanded angle, for a chosen minimum lesion (12-cell numbers)
    def lesion_at(B, cmd_deg, n=12):
        err = st.angle_error(np.radians(cmd_deg), B, cat)
        return cd.solve(AblationSettings(depth=float(seating_depth(err)),
                                         cells_per_tip_radius=n))["lesion_volume"] * 1e9
    from scipy.optimize import brentq

    def b_required(L_min, cmd_deg, n=12):
        f = lambda B: lesion_at(B, cmd_deg, n) - L_min
        if f(0.5) < 0:
            return np.nan
        return brentq(f, 0.005, 0.5, xtol=2e-4)
    req = {}
    for Lmin in (300.0, 330.0, 340.0):
        req[Lmin] = {cmd: b_required(Lmin, cmd) for cmd in (45, 60, 75)}
        print(f"  L_min {Lmin:.0f} mm^3: B needed  " +
              "  ".join(f"{c} deg -> {req[Lmin][c]*1e3:.0f} mT" for c in (45, 60, 75)))
    RESULTS["m5_required"] = {str(k): {str(c): float(v) for c, v in d.items()} for k, d in req.items()}

_path = FIGDIR / "extra_results.json"
_old = json.loads(_path.read_text()) if _path.exists() else {}
_old.update(json.loads(json.dumps(RESULTS, default=float)))
_path.write_text(json.dumps(_old, indent=1))
print("results -> figures/extra_results.json")
