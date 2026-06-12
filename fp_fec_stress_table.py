"""
FP vs FEC Sneddon analytical stress comparison table (manuscript Table 2).

Generates fp_vs_fec_stress_comparison.csv (50-500 nm) and
fp_vs_fec_stress_to_5pct.csv (300-4800 nm) in results_comparison/, and prints
LaTeX-ready rows for the manuscript table.

The FEC center stress uses the corrected I_B elliptic form (v0.2.1); the
functions mirror compare_punches.py exactly. A force-balance check
(integral of sigma_zz over the contact vs. the analytical load) is printed
for the deepest row as a self-test.

Material parameters are read from results_flat_punch/simulation_parameters.json.
Probe: flat-tip radius b = 10.728 um, cone surface at 60 deg from horizontal
(60 deg full cone angle).
"""
import json
import os

import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import ellipk, ellipkinc

# ============================================================================
# Parameters
# ============================================================================
flat_dir = "results_flat_punch"
output_dir = "results_comparison"
os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(flat_dir, "simulation_parameters.json")) as f:
    fp_params = json.load(f)

E_steel = fp_params["materials"]["steel"]["E_MPa"]
nu = fp_params["materials"]["steel"]["nu"]
mu = E_steel / (2.0 * (1.0 + nu))

b = 0.010728                 # mm, flat-tip radius (21.456 um face diameter)
alpha = np.radians(60.0)     # cone surface angle from horizontal

print(f"E = {E_steel} MPa, nu = {nu}, mu = {mu:.1f} MPa")
print(f"b = {b} mm, alpha = 60 deg from surface, tan(alpha) = {np.tan(alpha):.4f}")

# ============================================================================
# Sneddon analytical: flat punch (Sneddon 1965, eqs 6.1-6.3)
# ============================================================================

def flat_sneddon_stress_center(D, a):
    """sigma_zz(0) = -(2*mu*D)/(pi*(1-nu)*a)"""
    return -(2.0 * mu * D) / (np.pi * (1.0 - nu) * a)


def flat_sneddon_load(D, a):
    """P = 4*mu*a*D / (1-nu)"""
    return 4.0 * mu * a * D / (1.0 - nu)


# ============================================================================
# Sneddon analytical: frustum (flat-end cone) — mirrors compare_punches.py
# ============================================================================

def frustum_contact_radius(D_target):
    """Invert D = a*tan(alpha)*arccos(b/a) for a >= b."""
    if D_target <= 0:
        return b
    a_max = max(20.0 * b, 4.0 * D_target / (np.tan(alpha) * np.pi / 2)) + b

    def residual(a):
        return a * np.tan(alpha) * np.arccos(b / a) - D_target

    return brentq(residual, b * (1.0 + 1e-10), a_max, xtol=1e-14)


def frustum_load(a):
    """P = (2*mu*a^2*tan(alpha))/(1-nu) * [arccos(b/a) + (b/a)*sqrt(1-(b/a)^2)]"""
    beta = b / a
    return (2.0 * mu * a**2 * np.tan(alpha)) / (1.0 - nu) * (
        np.arccos(beta) + beta * np.sqrt(1.0 - beta**2))


def frustum_stress_zz(rho, a):
    """sigma_zz(rho, 0) under the frustum; corrected I_B / I_B' elliptic forms."""
    eps = a * np.tan(alpha)
    beta = b / a
    prefactor = -(2.0 * mu * eps) / (np.pi * a * (1.0 - nu))

    x = rho / a
    if x >= 1.0 - 1e-10 or abs(x - beta) < 1e-8:
        return np.nan

    if x < beta:
        def integrand_IA(t, _x=x, _b=beta):
            return np.arccos(_b / t) / np.sqrt(t**2 - _x**2)
        I_A, _ = integrate.quad(integrand_IA, beta, 1.0, points=[beta], limit=200)

        m = (x / beta)**2
        if m < 0.999:
            I_B = ellipk(m) - ellipkinc(np.arcsin(beta), m)
        else:
            def integrand_IB(t, _x=x, _b=beta):
                return 1.0 / np.sqrt((t**2 - _b**2) * (t**2 - _x**2))
            IB_raw, _ = integrate.quad(integrand_IB, beta, 1.0, points=[beta], limit=200)
            I_B = beta * IB_raw
        return prefactor * (I_A + I_B)

    def integrand_IA_prime(t, _x=x, _b=beta):
        return np.arccos(_b / t) / np.sqrt(t**2 - _x**2)
    I_A_prime, _ = integrate.quad(integrand_IA_prime, x, 1.0, points=[x], limit=200)

    m = (beta / x)**2
    I_B_prime = (beta / x) * (ellipk(m) - ellipkinc(np.arcsin(x), m))
    return prefactor * (I_A_prime + I_B_prime)


# ============================================================================
# Build rows
# ============================================================================

def make_row(D_nm):
    D = D_nm * 1e-6  # nm -> mm
    a = frustum_contact_radius(D)
    F_fp = flat_sneddon_load(D, b)
    F_fec = frustum_load(a)
    s_fp = flat_sneddon_stress_center(D, b)
    s_fec = frustum_stress_zz(0.0, a)
    p_fp = F_fp / (np.pi * b**2)
    p_fec = F_fec / (np.pi * a**2)
    d_center = (s_fec - s_fp) / s_fp * 100.0
    d_pavg = (p_fec - p_fp) / p_fp * 100.0
    return (D_nm, F_fp, F_fec, s_fp, s_fec, p_fp, p_fec, d_center, d_pavg, a / b)


HEADER = ("Depth (nm),F_fp (N),F_fec (N),sigma_center_fp (MPa),"
          "sigma_center_fec (MPa),P_avg_fp (MPa),P_avg_fec (MPa),"
          "Delta_sigma_center (%),Delta_P_avg (%),a/b")


def write_csv(path, depths):
    with open(path, "w") as f:
        f.write(HEADER + "\n")
        for D_nm in depths:
            r = make_row(D_nm)
            f.write(f"{r[0]},{r[1]:.4f},{r[2]:.4f},{r[3]:.1f},{r[4]:.1f},"
                    f"{r[5]:.1f},{r[6]:.1f},{r[7]:.2f},{r[8]:.2f},{r[9]:.4f}\n")
    print(f"Saved: {path}")


write_csv(os.path.join(output_dir, "fp_vs_fec_stress_comparison.csv"),
          range(50, 501, 50))
write_csv(os.path.join(output_dir, "fp_vs_fec_stress_to_5pct.csv"),
          range(300, 4801, 300))

# ============================================================================
# Self-test: force balance at the deepest row
# ============================================================================
D = 4800 * 1e-6
a = frustum_contact_radius(D)
# Integrate in two pieces, skirting the integrable corner singularity at rho = b
F_flat, _ = integrate.quad(lambda r: -frustum_stress_zz(r, a) * 2 * np.pi * r,
                           0.0, b * (1.0 - 1e-6), limit=400)
F_cone, _ = integrate.quad(lambda r: -frustum_stress_zz(r, a) * 2 * np.pi * r,
                           b * (1.0 + 1e-6), a * (1.0 - 1e-9), limit=400)
F_int = F_flat + F_cone
F_ana = frustum_load(a)
print(f"\nForce-balance check at D = 4800 nm: "
      f"integral {F_int:.4f} N vs analytical {F_ana:.4f} N "
      f"(rel. err. {abs(F_int - F_ana) / F_ana:.2e})")

# ============================================================================
# LaTeX rows for manuscript Table 2 + prose values
# ============================================================================
print("\nLaTeX rows (Depth & sigma_FP(0) & sigma_FEC(0) & sbar_FP & dsbar & a/b):")
for D_nm in range(300, 4801, 300):
    r = make_row(D_nm)
    print(f"        {r[0]:<4} & ${r[3]:.0f}$ & ${r[4]:.0f}$ & {r[5]:.0f} "
          f"& ${r[7]:.2f}$/${r[8]:.2f}$ & {r[9]:.3f} \\\\")


def dsbar_at(D_nm):
    r = make_row(D_nm)
    return r[8]


D_5pct = brentq(lambda d: dsbar_at(d) + 5.0, 3000, 5500, xtol=0.5)
print(f"\nProse values: dsbar(700) = {dsbar_at(700):.4f}%, "
      f"dsbar(2500) = {dsbar_at(2500):.4f}%, dsbar(5000) = {dsbar_at(5000):.4f}%")
print(f"|dsbar| = 5% crossing: D = {D_5pct:.0f} nm")
