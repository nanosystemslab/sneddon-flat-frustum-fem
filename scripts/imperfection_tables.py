"""
The analytical numbers behind the rounded-edge, tilt and edge-strain statements in the paper,
from frustum_analytical.py and no_slip_frustum.py.

Run from the repo root:
    python scripts/imperfection_tables.py | tee figures_contact/imperfection_analytic.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frustum_analytical as an  # noqa: E402
import no_slip_frustum as ns  # noqa: E402

B, ALPHA, NU = 10.728, np.radians(30.0), 0.28
E_STAR = 200_000.0 / (1.0 - NU**2)
D1, D5 = 0.1685, 0.8425       # the depths reported: pi b strain / 2 to the nearest 0.5 nm
print(f"b = {B} um, alpha = 30 deg, E* = {E_STAR:.2f} MPa; 1 % at D = {1e3*D1:.1f} nm, 5 % at D = {1e3*D5:.1f} nm")

print("\nRounded edge, edge radius rho, b the sharp-corner radius; change against the sharp FP at equal depth")
print(" rho nm  engage nm | punch   D nm   a-b nm  a-land nm  on flank  dF %     area %   p_peak/E*  r_peak-b nm")
for rho_nm in (10, 25, 50, 100, 200, 500, 1000):
    rho = 1e-3 * rho_nm
    engage = an.flank_engagement_depth(B, ALPHA, rho)
    for name, alpha in (("FP", 0.0), ("FEC", ALPHA)):
        for D in (D1, D5):
            s = an.rounded_solution_at_depth(D, B, alpha, rho, E_STAR)
            r_peak, p_peak = an.rounded_peak_pressure(s["a"], B, alpha, rho, E_STAR)
            print(f"{rho_nm:6d} {1e3*engage:9.1f}  | {name:4s} {1e3*D:7.1f} {1e3*(s['a']-B):8.2f} {1e3*(s['a']-s['land']):9.2f} "
                  f"{str(bool(s['on_flank'])):>6s} {100*s['F_ratio_minus_1']:8.3f} {100*s['area_change']:8.3f} "
                  f"{p_peak/E_STAR:9.3f} {1e3*(r_peak-B):9.1f}")

print("\nSame land: a rounded FEC and FP share a land only with different sharp-corner radii; their load ratio at equal land is 1 until contact leaves the arc")
print("\nFEC / FP - 1 at equal b and rho (%)")
print(" rho nm   D = 168.5   D = 842.5")
for rho_nm in (10, 25, 50, 100, 200, 500, 1000):
    rho = 1e-3 * rho_nm
    r = []
    for D in (D1, D5):
        fec = an.rounded_force_from_radius(an.rounded_radius_from_depth(D, B, ALPHA, rho), B, ALPHA, rho, E_STAR)
        fp = an.rounded_force_from_radius(an.rounded_radius_from_depth(D, B, 0.0, rho), B, 0.0, rho, E_STAR)
        r.append(100.0 * (fec / fp - 1.0))
    print(f"{rho_nm:6d} {r[0]:10.3f} {r[1]:10.3f}")

print("\nTilted flat punch in full contact (centre depth D, leading edge at phi = 0)")
print(" theta deg  offset nm  lift-off D nm  lift-off h nm  M(1 deg-free) / (E* b^3)   F/F_aligned at h = 842.5 nm from first contact")
for deg in (0.1, 0.27, 0.45, 0.5, 1.0, 1.87, 2.0, 2.2486, 3.0):
    th = np.radians(deg)
    off = an.first_contact_offset(th, B)
    lift = an.tilted_fp_liftoff_depth(th, B)
    h = D5
    full = 1.0 - off / h if h >= lift + off else float("nan")
    print(f"{deg:9.4f} {1e3*off:9.1f} {1e3*lift:12.1f} {1e3*(lift+off):13.1f} {an.tilted_fp_moment(th, B, E_STAR)/(E_STAR*B**3):14.5f} {full:14.4f}")
print(f"angle at which the trailing edge just stays down: D = 168.5 nm {np.degrees(an.tilted_fp_liftoff_angle(D1, B)):.3f} deg, "
      f"700 nm {np.degrees(an.tilted_fp_liftoff_angle(0.7, B)):.3f} deg, 842.5 nm {np.degrees(an.tilted_fp_liftoff_angle(D5, B)):.4f} deg")
print("Flank estimate at 842.5 nm from the local depth and the tilted flank (nm): leading, side, trailing")
for deg in (0.27, 0.5, 1.0, 2.0, 3.0):
    th = np.radians(deg)
    w = [1e3 * an.tilted_flank_width(phi, D5, th, B, ALPHA) for phi in (0.0, 0.5 * np.pi, np.pi)]
    print(f"  {deg:5.2f} deg: {w[0]:7.2f} {w[1]:7.2f} {w[2]:7.2f}")

print("\nEdge pressure of the linear solution at D = 842.5 nm")
s = an.solution_at_depth(D5, B, ALPHA, 200_000.0, NU)
for frac in (0.05, 0.20, 0.50):
    d_fp = B - np.sqrt(B**2 - (D5 / (np.pi * frac))**2)     # p = E* D / (pi sqrt(b^2 - rho^2)), solved for rho
    print(f"  FP: p/E* = {frac:.2f} at b - rho = {1e3*d_fp:8.1f} nm (near-edge form 2 b d: {1e3*(D5/(np.pi*frac))**2/(2.0*B):.1f} nm)")
print("  Pressure one flank length inside the corner, frustum, p/E*, by half-angle (at 5 % strain)")
for deg in (30.0, 45.0, 60.0, 72.4, 80.0):
    al = np.radians(deg)
    sol = an.solution_at_depth(D5, B, al, 200_000.0, NU)
    r = B - (sol["a"] - B)
    print(f"    alpha {deg:5.1f}: a-b = {1e3*(sol['a']-B):8.2f} nm, p/E* = {an.pressure(r, sol['a'], B, al, E_STAR)/E_STAR:.3f}")

print("\nRadial motion of the edge and full stick")
print(f"  u_r(b) = {1e3*an.radial_edge_displacement(D5, NU):.1f} nm, load excess by the radius shift {100*an.radial_load_excess(D5, B, NU):.2f} %")
print(f"  no-slip stiffness ratio {ns.stiffness_ratio(NU):.4f}")
xis = ns.xi_grid(an.xi_from_radius_ratio(s['a'] / B), 1200)
a = ns.radius_ratio(xis, NU)
print(f"  no-slip at xi = {xis[-1]:.4f}: a - b = {1e3*B*(a[-1]-1):.2f} nm, area {100*(a[-1]**2-1):.3f} %, load {100*ns.load_excess(xis, a)[-1]:.4f} %")

print("\nCertificate, TI-0177: diameter 21.46 um, RMS 13.2 nm, 1140 GPa, nu 0.07; model 1200 GPa, nu 0.2")
for E, nu in ((1200e3, 0.2), (1140e3, 0.07)):
    Es = E / (1.0 - nu**2)
    print(f"  E = {E/1e3:g} GPa, nu = {nu:g}: E* = {Es/1e3:.1f} GPa; E*_steel / E*_punch = {E_STAR/Es:.4f}")
print(f"  Height map's largest fall 110 nm across the face: {np.degrees(np.arctan(0.110/(2*B))):.3f} deg if planar")
print(f"  RMS 13.2 nm against the flank contact {1e3*(s['a']-B):.2f} nm and the 1 % value {1e3*(an.solution_at_depth(D1, B, ALPHA, 200_000.0, NU)['a']-B):.2f} nm")
