"""
Rigid flat punch and frustum with the imperfections a real probe has: a rounded
edge and a tilted face. Built on frustum_contact.py, with the same mesh, contact
law and solver, so the only changes from the ideal runs are the punch surface
and, for a tilt, the half model that a broken axial symmetry needs.

    mesh -> punches on the shared mesh -> depth sweep -> post-processing

The rounded edge has an analytical reference (frustum_analytical.rounded_*). So
does the tilted flat punch while the whole face stays in contact: the load does
not change at equal centre depth, the moment is (4/3) E* b^3 tan(theta), and the
trailing edge lifts off below D = 2 b tan(theta). Below that depth, and for the
tilted frustum's flank, the FEM is the result.

The depth D is that of the face centre, and a tilted punch first touches at
D = -first_contact_offset, so depths may be negative. h = D + offset is the depth
an instrument would read, measuring from first contact.

Run:
    python imperfect_contact.py --rounding-nm 100 --hmin-nm 8 --growth 0.3 --band-nm 24 --band-inner-nm 100
    python imperfect_contact.py --tilt-deg 1 --hmin-nm 16 --growth 0.3 --band-nm 24 --depths-nm 100,374.5,842.5
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
from mpi4py import MPI

import frustum_analytical as an
import frustum_contact as fc

B = fc.B_FLAT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Rigid punch with a rounded edge and a tilted face")
    parser.add_argument("--rounding-nm", type=float, default=0.0, help="edge radius (nm)")
    parser.add_argument("--tilt-deg", type=float, default=0.0, help="tilt of the punch (degrees)")
    parser.add_argument("--half-model", action="store_true", help="use the half model even with no tilt")
    parser.add_argument("--L-factor", type=float, default=100.0)
    parser.add_argument("--hmin-nm", type=float, default=8.0)
    parser.add_argument("--growth", type=float, default=0.3)
    parser.add_argument("--band-nm", type=float, default=12.0, help="fine strip outside r = b (nm)")
    parser.add_argument("--band-inner-nm", type=float, default=None,
                        help="fine strip inside r = b (nm); default: the edge radius")
    parser.add_argument("--hmax-factor", type=float, default=0.2)
    parser.add_argument("--depths-nm", type=str, default="168.5,300,500,700,842.5",
                        help="comma-separated centre depths (nm), solved in the order given")
    parser.add_argument("--punches", type=str, default="fp,fec")
    parser.add_argument("--sharp-baseline", action="store_true",
                        help="also run the ideal flat punch (no rounding, no tilt) on the same mesh, as fp_sharp")
    parser.add_argument("--kappa0", type=float, default=1e3)
    parser.add_argument("--max-newton", type=int, default=300,
                        help="Newton steps per depth; partial contact on a tilted punch takes about 50 from zero")
    parser.add_argument("--solver", choices=["gamg", "mumps"], default="gamg")
    parser.add_argument("--export-depth-nm", type=float, default=0.0, help="depth whose fields go to XDMF (<= 0: none)")
    parser.add_argument("--out-dir", type=str, default="results_imperfect/run")
    parser.add_argument("--mesh-only", action="store_true",
                        help="build the run's mesh, write its size to mesh_size.json and stop (sizing a job)")
    return parser.parse_args(argv)


def reference(punch, D, rounding, tilt):
    """Analytical load, contact radius and moment. With a tilt these hold only in full contact."""
    alpha = fc.ALPHA if punch == "fec" else 0.0
    d = max(D, 0.0)
    if rounding > 0.0:
        a = an.rounded_radius_from_depth(d, B, alpha, rounding)
        F = an.rounded_force_from_radius(a, B, alpha, rounding, fc.E_STAR)
    elif punch == "fec" and d > 0.0:
        a = an.radius_from_depth(d, B, alpha)
        F = an.force_from_radius(a, B, alpha, fc.E_STAR)
    else:
        a, F = B, an.fp_force(d, B, fc.E_STAR)
    return F, a, an.tilted_fp_moment(tilt, B, fc.E_STAR)


def main(argv=None):
    args = parse_args(argv)
    comm = MPI.COMM_WORLD

    def log(*msg):
        if comm.rank == 0:
            print(*msg, flush=True)

    rounding = 1e-3 * args.rounding_nm
    tilt = np.radians(args.tilt_deg)
    h_min = 1e-3 * args.hmin_nm
    band = 1e-3 * args.band_nm
    band_inner = rounding if args.band_inner_nm is None else 1e-3 * args.band_inner_nm
    sector = 180.0 if (tilt != 0.0 or args.half_model) else fc.SECTOR_DEG
    depths = 1e-3 * np.array([float(s) for s in args.depths_nm.split(",")])
    os.makedirs(args.out_dir, exist_ok=True)
    log(f"Rounding {args.rounding_nm:g} nm, tilt {args.tilt_deg:g} deg, {sector:.0f}-deg sector, "
        f"depths {', '.join(f'{1e3*d:g}' for d in depths)} nm")

    t0 = time.perf_counter()
    domain, _, facet_tags = fc.build_mesh(args.L_factor, h_min, args.growth, comm, h_max_factor=args.hmax_factor,
                                          band=band, band_inner=band_inner, sector_deg=sector)
    t_mesh = time.perf_counter() - t0
    num_cells = domain.topology.index_map(3).size_global
    log(f"Mesh: {num_cells} tetrahedra ({t_mesh:.1f} s)")
    if args.mesh_only:
        if comm.rank == 0:
            size = {"cells": int(num_cells), "vertices": int(domain.topology.index_map(0).size_global),
                    "sector_deg": sector, "mesh_seconds": t_mesh, "ranks": comm.size,
                    "args": list(sys.argv[1:] if argv is None else argv)}
            with open(os.path.join(args.out_dir, "mesh_size.json"), "w") as f:
                json.dump(size, f, indent=2)
        return

    punches = [p.strip() for p in args.punches.split(",") if p.strip()]
    runs = [(p, p, rounding, tilt) for p in punches]
    if args.sharp_baseline:
        runs.append(("fp_sharp", "fp", 0.0, 0.0))

    r_line = fc.profile_radii(args.L_factor)
    azimuths = {"leading": 0.0, "side": 0.5 * np.pi, "trailing": np.pi} if sector >= 180.0 else {"side": 0.25 * np.pi}
    edge_thetas = (np.radians(np.arange(2.5, 180.0, 5.0)) if sector >= 180.0
                   else np.radians(np.arange(1.5, 90.0, 3.0)))
    nodes = fc.ring_nodes(h_min, args.growth, r_out=B + band + 8.0 * h_min, band=band)
    results = {}
    num_dofs = None
    fp_solution = None
    for name, punch, rho, theta in runs:
        log(f"\n=== {name} (rounding {1e3*rho:g} nm, tilt {np.degrees(theta):g} deg) ===")
        t_setup = time.perf_counter()
        model = fc.setup_model(domain, facet_tags, punch, kappa0=args.kappa0, solver=args.solver,
                               rounding=rho, tilt=theta, sector_deg=sector)
        num_dofs = model.V.dofmap.index_map.size_global * model.V.dofmap.index_map_bs
        log(f"  DOFs: {num_dofs} (setup {time.perf_counter() - t_setup:.1f} s)")
        if punch == "fec" and fp_solution is not None:
            fc.start_from(model, *fp_solution)
            log("  First depth starts from the flat punch's solution")
        alpha = fc.ALPHA if punch == "fec" else 0.0
        offset = an.first_contact_offset(theta, B, alpha, rho)
        r1, r2 = an.rounded_arc_limits(B, alpha, rho)
        rows = []
        for D in depths:
            if name == "fp_sharp" and D <= 0.0:       # an aligned punch only touches below the surface
                continue
            t_solve = time.perf_counter()
            res = fc.solve_depth(model, D, max_it=args.max_newton)
            t_solve = time.perf_counter() - t_solve
            F_ref, a_ref, M_ref = reference(punch, D, rho, theta)
            edges = fc.contact_edge_search(model, edge_thetas, 0.0 if theta != 0.0 else max(r1 - 5.0 * h_min, 0.0),
                                           B + max(band, 2.0 * rho) + 8.0 * h_min,
                                           n_coarse=int(min(1500, 2 + (B if theta != 0.0 else 5.0 * rho + 16.0 * h_min) / h_min)))
            row = {
                "D_um": float(D),
                "h_first_contact_um": float(D + offset),
                "F_fem_uN": float(res["F"]),
                "F_bottom_uN": float(res["F_bottom"]),
                "force_balance_rel": float(res["F_bottom"] / res["F"] - 1.0),
                "F_analytical_uN": float(F_ref),
                "F_error_rel": float(res["F"] / F_ref - 1.0) if F_ref > 0.0 else None,
                "M_fem_uNum": None if res["M"] is None else float(res["M"]),
                "M_analytical_uNum": float(M_ref),
                "full_contact_expected": bool(D >= an.tilted_fp_liftoff_depth(theta, B)),
                "contact_area_um2": float(res["contact_area"]),
                "contact_area_rel": float(res["contact_area"] / (np.pi * B**2)),
                "contact_radius_um": float(res["contact_radius"]),
                "contact_radius_analytical_um": float(a_ref),
                "edge_mean_um": float(np.nanmean(edges)) if np.isfinite(edges).any() else None,
                "edge_leading_um": float(edges[0]) if np.isfinite(edges[0]) else None,
                "edge_trailing_um": float(edges[-1]) if np.isfinite(edges[-1]) else None,
                "max_penetration_um": float(res["max_penetration"]),
                "newton_iterations": int(res["newton_iterations"]),
                "solve_time_s": float(t_solve),
            }
            rows.append(row)
            log(f"  D = {1e3*D:7.2f} nm (h = {1e3*(D+offset):7.2f}): F = {res['F']/1e3:10.4f} mN (ref {F_ref/1e3:10.4f}), "
                f"M = {float('nan') if res['M'] is None else res['M']/1e3:10.3f} mN um (ref {M_ref/1e3:10.3f}), area/pi b^2 = {row['contact_area_rel']:.5f}, "
                f"edge {1e3*(np.nanmean(edges)-B) if np.isfinite(edges).any() else np.nan:+.2f} nm, "
                f"{res['newton_iterations']} Newton its, balance {row['force_balance_rel']:+.1e}, {t_solve:.0f} s")

            profile = {}
            for key, phi in azimuths.items():
                profile[f"w_{key}_um"] = fc.surface_displacement(model, r_line, phi)
                profile[f"p_{key}_MPa"], profile[f"area_{key}_um2"] = fc.wedge_pressure(
                    model, nodes, phi, np.radians(15.0))
            p_ring, ring_area = fc.ring_pressure(model, nodes)
            if comm.rank == 0:
                np.savez_compressed(os.path.join(args.out_dir, f"profile_{name}_D{1e3*D:g}nm.npz"),
                                    r_um=r_line, nodes_um=nodes, p_ring_MPa=p_ring, ring_area_um2=ring_area,
                                    edge_theta_rad=edge_thetas, edge_um=edges, D_um=D, **profile)
            if args.export_depth_nm > 0.0 and np.isclose(1e3 * D, args.export_depth_nm):
                fc.export_fields(model, os.path.join(args.out_dir, f"fields_{name}_D{1e3*D:g}nm.xdmf"))
        results[name] = rows
        if name == "fp":
            fp_solution = (model.uh, float(model.depth.value))
            # A tilted frustum does not start from the flat punch: it starts from zero and extrapolates from its own depths
            if theta != 0.0:
                fp_solution = None

    if comm.rank == 0:
        summary = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model": "rigid punch with a rounded edge and a tilted face, frictionless penalty contact",
            "imperfection": {"rounding_um": rounding, "tilt_deg": args.tilt_deg},
            "geometry": {"b_um": B, "half_angle_deg": fc.HALF_ANGLE_DEG, "sector_deg": sector,
                         "L_factor": args.L_factor, "R_um": args.L_factor * B, "H_um": args.L_factor * B},
            "material": {"E_MPa": fc.E_SUBSTRATE, "nu": fc.NU_SUBSTRATE, "E_star_MPa": fc.E_STAR},
            "mesh": {"cells": int(num_cells), "dofs": int(num_dofs), "h_min_um": h_min, "growth": args.growth,
                     "band_um": band, "band_inner_um": band_inner, "mesh_time_s": t_mesh},
            "contact": {"method": "penalty", "kappa0": args.kappa0},
            "solver": {"linear": args.solver, "mpi_ranks": comm.size},
            "edge_search": fc.EDGE_SEARCH_VERSION,
            "results": results,
        }
        with open(os.path.join(args.out_dir, "simulation_parameters.json"), "w") as f:
            json.dump(summary, f, indent=2)
        lines = ["run,D_nm,h_nm,F_fem_mN,F_ref_mN,M_fem_mNum,M_ref_mNum,area_rel,edge_mean_um,edge_lead_um,edge_trail_um,newton_its"]
        fmt = lambda v: "" if v is None else f"{v:.6f}"
        for name, rows in results.items():
            for r in rows:
                lines.append(f"{name},{1e3*r['D_um']:g},{1e3*r['h_first_contact_um']:.3f},{r['F_fem_uN']/1e3:.8g},"
                             f"{r['F_analytical_uN']/1e3:.8g},{'' if r['M_fem_uNum'] is None else format(r['M_fem_uNum']/1e3, '.8g')},{r['M_analytical_uNum']/1e3:.8g},"
                             f"{r['contact_area_rel']:.6f},{fmt(r['edge_mean_um'])},{fmt(r['edge_leading_um'])},"
                             f"{fmt(r['edge_trailing_um'])},{r['newton_iterations']}")
        with open(os.path.join(args.out_dir, "load_depth.csv"), "w") as f:
            f.write("\n".join(lines) + "\n")
        log(f"\nResults saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
