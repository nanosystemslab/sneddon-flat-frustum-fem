"""
Sneddon (1965, Int. J. Engng Sci. 3:47) flat cylindrical punch, Eqs. 6.1-6.3.
Units: mm, N, MPa.
"""

import numpy as np


def flat_punch_force_displacement(a, D, E, nu):
    """Eq. 6.1: load P = 4 mu a D / (1 - nu)."""
    mu = E / (2 * (1 + nu))
    P = (4 * mu * a * D) / (1 - nu)
    return P


def flat_punch_stress(r, a, D, E, nu):
    """Eq. 6.2: sigma_zz(r, 0) for 0 <= r < a, negative in compression."""
    r = np.asarray(r)

    if np.any(r < 0):
        raise ValueError("r must be non-negative")
    if np.any(r >= a):
        raise ValueError(f"r must be less than a={a}")

    mu = E / (2 * (1 + nu))
    sigma_zz = -(2 * mu * D) / (np.pi * (1 - nu) * np.sqrt(a**2 - r**2))

    return sigma_zz


def flat_punch_displacement(r, a, D):
    """Eq. 6.3: surface displacement (2D/pi) arcsin(a/r) for r > a."""
    r = np.asarray(r)

    if np.any(r <= a):
        raise ValueError(f"r must be greater than a={a}")
    u_z = (2 * D / np.pi) * np.arcsin(a / r)

    return u_z


def flat_punch_full_solution(a, D, E, nu, r_contact=None, r_free=None):
    """Eqs. 6.1-6.3 together; stress at r_contact (< a) and displacement at r_free (> a) if given."""
    mu = E / (2 * (1 + nu))
    P = flat_punch_force_displacement(a, D, E, nu)

    result = {
        'P': P,
        'mu': mu,
        'a': a,
        'D': D,
        'E': E,
        'nu': nu
    }

    if r_contact is not None:
        r_contact = np.asarray(r_contact)
        r_valid = r_contact[r_contact < a * 0.999]  # away from the edge singularity
        if len(r_valid) > 0:
            sigma_zz = flat_punch_stress(r_valid, a, D, E, nu)
            result['stress_r'] = r_valid
            result['stress'] = sigma_zz

    if r_free is not None:
        r_free = np.asarray(r_free)
        r_valid = r_free[r_free > a]
        if len(r_valid) > 0:
            u_z = flat_punch_displacement(r_valid, a, D)
            result['disp_r'] = r_valid
            result['disp'] = u_z

    return result


def penetration_from_force(P, a, E, nu):
    """Inverse of Eq. 6.1: D = P (1 - nu) / (4 mu a)."""
    mu = E / (2 * (1 + nu))
    D = P * (1 - nu) / (4 * mu * a)
    return D


def print_solution_summary(sol):
    """Print a flat_punch_full_solution result."""
    print("="*70)
    print("SNEDDON ANALYTICAL SOLUTION - FLAT-END CYLINDRICAL PUNCH")
    print("="*70)

    print("\nGeometry:")
    print(f"  Punch radius: a = {sol['a']:.4f} mm")
    print(f"  Penetration depth: D = {sol['D']:.6f} mm")

    print("\nMaterial Properties:")
    print(f"  Young's modulus: E = {sol['E']:,.0f} MPa = {sol['E']/1000:.0f} GPa")
    print(f"  Poisson's ratio: ν = {sol['nu']:.3f}")
    print(f"  Shear modulus: μ = {sol['mu']:,.0f} MPa")

    print("\nLoad (Equation 6.1):")
    print(f"  P = 4μaD/(1-ν) = {sol['P']:.6f} N")

    if 'stress_r' in sol:
        print("\nStress Under Punch (Equation 6.2):")
        print(f"  σ_zz(r, 0) = -(2μD) / (π(1-ν)√(a²-r²))")
        print(f"  Evaluated at {len(sol['stress_r'])} points")
        print(f"  Range: r ∈ [0, {sol['stress_r'].max():.4f}] mm")
        print(f"  σ_zz range: [{sol['stress'].max():.2f}, {sol['stress'].min():.2f}] MPa")
        print(f"  (Note: singularity at r = a)")

    if 'disp_r' in sol:
        print("\nDisplacement Outside Contact (Equation 6.3):")
        print(f"  u_z(r, 0) = (2D/π) sin⁻¹(a/r)")
        print(f"  Evaluated at {len(sol['disp_r'])} points")
        print(f"  Range: r ∈ [{sol['disp_r'].min():.4f}, {sol['disp_r'].max():.4f}] mm")
        print(f"  u_z range: [{sol['disp'].min():.6f}, {sol['disp'].max():.6f}] mm")

    print("\n" + "="*70)


if __name__ == "__main__":
    a = 0.1       # mm
    D = 0.001     # mm
    E = 200_000   # MPa
    nu = 0.28

    r_contact = np.linspace(0, 0.099, 50)
    r_free = np.linspace(0.11, 3.0, 50)

    sol = flat_punch_full_solution(a, D, E, nu,
                                     r_contact=r_contact,
                                     r_free=r_free)

    print_solution_summary(sol)

    P = 31.416  # N
    D_computed = penetration_from_force(P, a, E, nu)
    print(f"\nInverse calculation:")
    print(f"  Given P = {P:.3f} N")
    print(f"  Computed D = {D_computed:.6f} mm")
