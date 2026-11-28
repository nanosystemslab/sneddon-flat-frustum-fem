"""
Convergence of the Koa studies of frustum_contact.py (mesh, grading, domain size,
penalty) from results_koa/<run>/simulation_parameters.json.

Usage: python analyze_convergence.py [results_dir]
"""

import json
import pathlib
import sys

import numpy as np
from scipy.optimize import brentq

DEPTHS_UM = (0.7, 0.8425)            # the reviewer's 700 nm and the 5 % small-strain limit
# The studies of hpc/koa/manifest_*.txt: the parameters each one holds fixed
MESH = {"L_factor": 100, "growth": 0.3, "kappa0": 1e3, "band_um": 0.0}          # varies h_min
GROWTH = {"L_factor": 100, "h_min_um": 0.004, "kappa0": 1e3, "band_um": 0.0}    # varies growth
DOMAIN = {"h_min_um": 0.008, "growth": 0.3, "kappa0": 1e3, "band_um": 0.0}      # varies L
PENALTY = {"L_factor": 100, "h_min_um": 0.008, "growth": 0.3, "band_um": 0.0}   # varies kappa0
BAND = {"L_factor": 100, "growth": 0.3, "kappa0": 1e3, "band_um": 0.012}        # varies h_min, 12 nm flank band
REFERENCE = {"L_factor": 100, "h_min_um": 0.004, "growth": 0.3, "kappa0": 1e3}
DEFAULTS = {"band_um": 0.0,          # older runs have no band key
            "quadrature_degree": 6}  # nor a quadrature key: they used 6 (mesh_h8 matches quad_q6_h8 exactly)
QUAD = {"quadrature_degree": 6}     # the studies hold the contact quadrature at the default
for _study in ("MESH", "GROWTH", "DOMAIN", "PENALTY", "BAND"):
    globals()[_study] = {**globals()[_study], **QUAD}


def load_runs(results_dir, half_angle_deg=30.0):
    """
    {run name: summary} for every finished run (one with a simulation_parameters.json)
    at the given cone half-angle; the convergence studies are all at 30 deg, and the
    52 and 72 deg runs (manifest_angle.txt) are another geometry. Runs without the key
    predate the option and are at 30 deg. half_angle_deg=None keeps every run.
    """
    runs = {path.parent.name: json.loads(path.read_text())
            for path in sorted(pathlib.Path(results_dir).glob("*/simulation_parameters.json"))}
    if half_angle_deg is None:
        return runs
    return {name: s for name, s in runs.items()
            if s.get("geometry", {}).get("half_angle_deg", 30.0) == half_angle_deg}


def _param(summary, name):
    """A run parameter (L_factor, h_min_um, growth, kappa0) from its summary."""
    for section in ("geometry", "mesh", "contact"):
        if name in summary.get(section, {}):
            return summary[section][name]
    if name in DEFAULTS:
        return DEFAULTS[name]
    raise KeyError(name)


def series(runs, vary, fixed, punch, D_um, field):
    """`field` at depth D_um across runs sharing `fixed`, ordered coarsest `vary` first."""
    picked = []
    for summary in runs.values():
        if all(np.isclose(_param(summary, k), v) for k, v in fixed.items()):
            row = next(r for r in summary["results"][punch] if abs(r["D_um"] - D_um) < 1e-9)
            if field in row:
                picked.append((_param(summary, vary), row[field]))
    picked.sort(key=lambda pv: -pv[0])
    unique = []                      # repeat runs of one setting (e.g. quad_q6 = mesh_h8) count once
    for p, v in picked:
        if unique and np.isclose(unique[-1][0], p):
            if not np.allclose(unique[-1][1], v, rtol=1e-9, atol=1e-12):
                raise ValueError(f"runs at {vary} = {p} disagree: {unique[-1][1]} vs {v}")
            continue
        unique.append((p, v))
    return np.array([p for p, _ in unique]), np.array([v for _, v in unique])


def power_law_limit(h, F):
    """F_inf and order p of F = F_inf + C h^p through three levels h[0] > h[1] > h[2], any spacing."""
    h0, h1, _ = np.asarray(h, dtype=float) / h[2]
    F0, F1, F2 = np.asarray(F, dtype=float)
    d_coarse, d_fine = F0 - F1, F1 - F2
    # (h0^p - h1^p) / (h1^p - 1) increases with p, from log(h0/h1) / log(h1) at p -> 0
    shape = lambda p: (h0**p - h1**p) / (h1**p - 1.0) - d_coarse / d_fine
    if d_coarse * d_fine <= 0.0 or shape(0.05) >= 0.0:
        raise ValueError("levels are not in the asymptotic range: no power law with a positive order fits them")
    p = brentq(shape, 0.05, 20.0)
    return F2 - d_fine / (h1**p - 1.0), p


def extrapolate_inverse_L(L, F):
    """Least-squares fit F = F_inf + c / L over the domain sizes L; returns (F_inf, c)."""
    A = np.column_stack([np.ones(len(L)), 1.0 / np.asarray(L, dtype=float)])
    (F_inf, c), *_ = np.linalg.lstsq(A, np.asarray(F, dtype=float), rcond=None)
    return F_inf, c


def error_budget(runs, punch, D_um):
    """Split the REFERENCE run's load error into domain, grading, penalty and residual (assumed additive)."""
    def at(x, y, value):
        return y[np.isclose(x, value)][0]

    h, e_h = series(runs, "h_min_um", MESH, punch, D_um, "F_error_rel")
    total = at(h, e_h, REFERENCE["h_min_um"])
    L, e_L = series(runs, "L_factor", DOMAIN, punch, D_um, "F_error_rel")      # largest L first
    domain = at(L, e_L, REFERENCE["L_factor"]) - extrapolate_inverse_L(L, e_L)[0]
    domain_largest = at(L, e_L, REFERENCE["L_factor"]) - power_law_limit(1.0 / L[2::-1], e_L[2::-1])[0]
    g, e_g = series(runs, "growth", GROWTH, punch, D_um, "F_error_rel")
    grading = at(g, e_g, REFERENCE["growth"]) - power_law_limit(g[-3:], e_g[-3:])[0]
    k, e_k = series(runs, "kappa0", PENALTY, punch, D_um, "F_error_rel")       # stiffest first
    penalty = at(k, e_k, REFERENCE["kappa0"]) - power_law_limit(1.0 / k[::-1], e_k[::-1])[0]
    rest = total - grading - penalty
    return {"total": total, "domain": domain, "domain_largest": domain_largest,
            "grading": grading, "penalty": penalty,
            "residual": rest - domain, "residual_largest": rest - domain_largest}


def _pct(x):
    return f"{100 * x:+.4f}"


def _line(label, values, errors):
    return f"    {label:9s}" + "  ".join(f"{v:>7g}: {_pct(e)}" for v, e in zip(values, errors))


def _print_limit(x, y):
    """Print the power-law limit over the finest three levels; returns it, or None."""
    if len(x) < 3:
        return None
    try:
        limit, p = power_law_limit(x[-3:], y[-3:])
    except ValueError as err:
        print(f"      {err}")
        return None
    print(f"      limit over the finest three: {_pct(limit)} (order {p:.2f})")
    return limit


def report_frustum(runs, name, study, D):
    """The frustum relative to the flat punch along one h_min series at depth D (um)."""
    h, F_fp = series(runs, "h_min_um", study, "fp", D, "F_fem_uN")
    if not len(h):
        return
    b = next(iter(runs.values()))["geometry"]["b_um"]
    _, F_fec = series(runs, "h_min_um", study, "fec", D, "F_fem_uN")
    _, hb_fp = series(runs, "h_min_um", study, "fp", D, "F_analytical_uN")
    _, hb_fec = series(runs, "h_min_um", study, "fec", D, "F_analytical_uN")
    print(f"  {name}: FEC/FP - 1 (%), handbook {_pct(hb_fec[0] / hb_fp[0] - 1)}")
    print(_line("h_min nm", 1e3 * h, F_fec / F_fp - 1))
    _print_limit(h, F_fec / F_fp - 1)
    _, a = series(runs, "h_min_um", study, "fec", D, "contact_radius_um")
    _, a_hb = series(runs, "h_min_um", study, "fec", D, "contact_radius_analytical_um")
    print(f"  {name}: FEC contact a - b (nm), handbook {1e3 * (a_hb[0] - b):.2f} "
          f"(area change {_pct((a_hb[0] / b)**2 - 1)} %)")
    print("    from area " + "  ".join(f"{1e3 * hi:>7g}: {1e3 * (ai - b):+.2f}" for hi, ai in zip(h, a)))
    h_e, edge = series(runs, "h_min_um", study, "fec", D, "contact_edge_um")
    _, sd = series(runs, "h_min_um", study, "fec", D, "contact_edge_sd_um")
    if len(h_e):
        print("    on rays   " + "  ".join(f"{1e3 * hi:>7g}: {1e3 * (ei - b):+.2f} (sd {1e3 * si:.2f})"
                                       for hi, ei, si in zip(h_e, edge, sd)))
        print("    area change % " + "  ".join(f"{1e3 * hi:>7g}: {_pct((ei / b)**2 - 1)}" for hi, ei in zip(h_e, edge)))
        if len(h_e) >= 3:
            try:
                limit, p = power_law_limit(h_e[-3:], edge[-3:])
                print(f"      limit over the finest three: a - b = {1e3 * (limit - b):+.2f} nm (order {p:.2f})")
            except ValueError as err:
                print(f"      {err}")


def report_depth(runs, D):
    """Load error vs the handbook across every study at depth D (um)."""
    print(f"\n=== D = {1e3 * D:g} nm: F_FEM / F_handbook - 1 (%) ===")
    for punch in ("fp", "fec"):
        print(f"  {punch.upper()}")
        h, e = series(runs, "h_min_um", MESH, punch, D, "F_error_rel")
        print(_line("h_min nm", 1e3 * h, e))
        mesh_limit = _print_limit(h, e)
        g, e_g = series(runs, "growth", GROWTH, punch, D, "F_error_rel")
        print(_line("growth", g, e_g))
        _print_limit(g, e_g)
        L, e_L = series(runs, "L_factor", DOMAIN, punch, D, "F_error_rel")
        print(_line("L / b", L, e_L))
        if len(L) >= 3:
            e_inf, c = extrapolate_inverse_L(L, e_L)
            print(f"      fit e_inf + c / L: e_inf = {_pct(e_inf)}, c = {100 * c:.2f} % b")
            at_100 = e_L[np.isclose(L, 100)]
            if mesh_limit is not None and len(at_100):
                print(f"      mesh limit + domain correction: {_pct(mesh_limit + e_inf - at_100[0])}")
        k, e_k = series(runs, "kappa0", PENALTY, punch, D, "F_error_rel")
        print(_line("kappa0", k, e_k))

    for name, study in (("mesh study", MESH), ("12 nm flank band", BAND)):
        report_frustum(runs, name, study, D)

    print("  Error budget of the reference run (L = 100 b, h_min 4 nm, growth 0.3, kappa0 1e3), %:")
    print(f"    {'':4s} {'total':>7} {'domain':>7} {'grading':>7} {'penalty':>7} {'residual':>8}")
    for punch in ("fp", "fec"):
        try:
            bud = error_budget(runs, punch, D)
        except (IndexError, ValueError) as err:
            print(f"    {punch.upper():4s} incomplete: {err}")
            continue
        print(f"    {punch.upper():4s} " + " ".join(_pct(bud[k]) for k in ("total", "domain", "grading", "penalty"))
              + f"  {_pct(bud['residual'])}   (domain from the three largest L: {_pct(bud['domain_largest'])},"
              f" residual {_pct(bud['residual_largest'])})")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    results_dir = args[0] if args else "results_koa"
    runs = load_runs(results_dir)
    print(f"{len(runs)} runs in {results_dir}")
    print(f"  {'run':16s} {'L/b':>5} {'h_min nm':>8} {'growth':>6} {'kappa0':>7} {'dofs':>9} {'ranks':>5} {'solve s':>8}")
    for name, s in runs.items():
        t = sum(r["solve_time_s"] for rows in s["results"].values() for r in rows)
        print(f"  {name:16s} {s['geometry']['L_factor']:5g} {1e3 * s['mesh']['h_min_um']:8g} "
              f"{s['mesh']['growth']:6g} {s['contact']['kappa0']:7g} {s['mesh']['dofs']:9d} "
              f"{s['solver']['mpi_ranks']:5d} {t:8.0f}")
    for D in DEPTHS_UM:
        report_depth(runs, D)


if __name__ == "__main__":
    main()
