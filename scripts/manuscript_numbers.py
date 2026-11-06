"""
Recompute the rigid-punch FEM numbers quoted in the manuscript from results_koa/ and the
handbook solution, and report whether each one appears in the text, so that a rewrite
cannot drift from the data. Run from the repo root:

    python scripts/manuscript_numbers.py path/to/manuscript.tex

A MISSING line means the value printed here is not in the text as formatted here.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402

B, ALPHA, E, NU = 10.728, np.radians(30.0), 200_000.0, 0.28
KOA = REPO / "results_koa"


def rows(run, punch):
    return json.loads((KOA / run / "simulation_parameters.json").read_text())["results"][punch]


def at(run, punch, D):
    return next(r for r in rows(run, punch) if abs(r["D_um"] - D) < 1e-9)


def ratio(run, D):
    return 100.0 * (at(run, "fec", D)["F_fem_uN"] / at(run, "fp", D)["F_fem_uN"] - 1.0)


def edge(run, D):
    r = at(run, "fec", D)
    return 1e3 * (r["contact_edge_um"] - B), 1e3 * r["contact_edge_sd_um"]


def limit(v4, v2, v1):
    """Extrapolate three values on a mesh halved twice."""
    order = np.log2((v2 - v4) / (v1 - v2))
    return v1 + (v1 - v2) / (2.0**order - 1.0)


def expected():
    bands = ["band12_h4_g0.3", "band12_h2_g0.3", "band12_h1_g0.3"]
    out = []
    add = lambda label, text: out.append((label, text))
    add("FP error at h_min = 1 nm", f"+{100*at(bands[2], 'fp', 0.8425)['F_error_rel']:.3f}")
    r = [ratio(b, 0.8425) for b in bands]
    for b, v in zip((4, 2, 1), r):
        add(f"FEC/FP - 1 at h_min = {b} nm", f"+{v:.4f}")
    add("FEC/FP - 1, limit", f"+{limit(*r):.4f}")
    e = [edge(b, 0.8425) for b in bands]
    for b, (m, sd) in zip((4, 2, 1), e):
        add(f"edge at h_min = {b} nm", f"{m:.2f}")
        add(f"edge s.d. at h_min = {b} nm", f"{sd:.2f}")
    add("edge, limit", f"{limit(*[m for m, _ in e]):.2f}")
    area = 100.0 * ((B + 1e-3 * e[2][0])**2 / B**2 - 1.0)
    add("area excess at h_min = 1 nm", f"+{area:.4f}")

    ref = an.solution_at_depth(0.8425, B, ALPHA, E, NU)
    add("handbook load ratio", f"+{100*ref['F_ratio_minus_1']:.4f}")
    add("handbook flank", f"{1e3*(ref['a']-B):.2f}")
    add("handbook area", f"+{100*((ref['a']/B)**2-1):.4f}")
    D_same = 0.8425 * (1.0 + at(bands[2], "fp", 0.8425)["F_error_rel"])
    add("depth at which the handbook FP carries the FEM load", f"{1e3*D_same:.1f}")
    same = an.solution_at_depth(D_same, B, ALPHA, E, NU)
    add("handbook ratio at that depth", f"+{100*same['F_ratio_minus_1']:.4f}")
    add("handbook flank at that depth", f"{1e3*(same['a']-B):.2f}")

    D7 = 0.7
    r7 = [ratio(b, D7) for b in bands]
    e7 = [edge(b, D7)[0] for b in bands]
    ref7 = an.solution_at_depth(D7, B, ALPHA, E, NU)
    add("FEC/FP - 1 at 700 nm", f"+{r7[2]:.4f}")
    add("handbook at 700 nm", f"+{100*ref7['F_ratio_minus_1']:.4f}")
    add("edge at 700 nm", f"{e7[2]:.2f}")
    add("handbook flank at 700 nm", f"{1e3*(ref7['a']-B):.2f}")
    add("area at 700 nm", f"+{100*((B+1e-3*e7[2])**2/B**2-1):.4f}")
    add("handbook area at 700 nm", f"+{100*((ref7['a']/B)**2-1):.4f}")

    h8 = at("mesh_h8_g0.3", "fp", 0.8425)["F_error_rel"]
    for name, label in (("dom_L25_h8", 25), ("dom_L50_h8", 50), ("dom_L200_h8", 200), ("dom_L400_h8", 400)):
        add(f"domain error at L/b = {label}", f"+{100*at(name, 'fp', 0.8425)['F_error_rel']:.2f}")
    add("domain error at L/b = 100", f"+{100*h8:.2f}")
    add("penalty k0 = 1e2", f"+{100*at('pen_k1e2_h8', 'fp', 0.8425)['F_error_rel']:.3f}")
    add("penalty k0 = 1e3", f"+{100*h8:.3f}")
    add("penalty k0 = 1e4", f"+{100*at('pen_k1e4_h8', 'fp', 0.8425)['F_error_rel']:.3f}")
    return out


def main():
    tex = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else ""
    bad = 0
    for label, text in expected():
        found = text in tex
        bad += not found
        print(f"{'ok     ' if found else 'MISSING'} {label:54s} {text}")
    print(f"{bad} missing")


if __name__ == "__main__":
    main()
