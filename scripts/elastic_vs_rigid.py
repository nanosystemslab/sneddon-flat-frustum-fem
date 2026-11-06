"""
Stage 3 of the elastic-punch FEM (Reviewer 3 item 2): the diamond punches'
depth sweep (elastic_punch_contact.py) against the rigid punches' on the same
substrate mesh (frustum_contact.py). For each punch and displacement D of the
punch's top it prints:
  - the load against the rigid punch's, and against the reduced-modulus
    estimate: the substrate's compliance D / F_rigid in series with the punch
    as a half-space, 1 / (2 b E*_punch), alone and with its shaft in uniaxial
    stress, H / (pi E b R), R the radius at its top;
  - the load against reciprocity: raising the rigid punch's surface by the
    elastic punch's shortening c lowers its load by N sum_k F_k c_k / D, with
    F_k the rigid punch's ring forces, exactly while the contact set stays put
    (test_punch_rise_unloads_the_flat_punch_by_reciprocity);
  - D split into the substrate's indentation w and the punch's shortening c at
    the axis, which add up to D less the penalty's penetration, and c at the
    flat edge;
  - the load-weighted shortening sum F_k c_k / F as the shaft's plus a
    fraction of the half-space tip's F / (2 b E*_punch);
  - the punch's series compliance D (1 - F / F_rigid) / F: by reciprocity
    its shortening weighted by the rigid punch's pressure, per unit load, so
    that F = F_rigid(D - C F); as the shaft's H / (pi E b R) plus a fraction
    of the half-space tip's 1 / (2 b E*_punch);
  - for the frustum, the contact edge against the rigid punch's at the same D
    and at the depth where the rigid punch carries the same load;
then the frustum's load over the flat punch's at the same D and at the same
axis indentation w(0).

Run from the repo root with the two runs' folders, e.g.
    python scripts/elastic_vs_rigid.py results_elastic_punch/band12_h8_g0.3 results_frustum_contact/band12_h8_g0.3 \
        | tee figures_contact/elastic_vs_rigid_h8.txt
"""
import json
import sys
from pathlib import Path

import numpy as np



def summary(folder):
    return json.loads((Path(folder) / "simulation_parameters.json").read_text())


def profile(folder, punch, D):
    return np.load(Path(folder) / f"profile_{punch}_D{1e3 * D:g}nm.npz")


def main():
    elastic_dir, rigid_dir = sys.argv[1:3]
    el, rg = summary(elastic_dir), summary(rigid_dir)
    if el["mesh"]["cells"] != rg["mesh"]["cells"]:
        print(f"WARNING: substrate meshes differ ({el['mesh']['cells']} vs {rg['mesh']['cells']} cells)")
    b, H = el["geometry"]["b_um"], el["geometry"]["punch_height_um"]
    alpha = np.radians(el["geometry"]["half_angle_deg"])
    punch_mat, sub_mat = el["material"]["punch"], el["material"]["substrate"]
    E, E_star = punch_mat["E_MPa"], punch_mat["E_star_MPa"]
    C_tip = 1.0 / (2.0 * b * E_star)                          # the punch as a half-space, um/uN
    print(f"Elastic run {elastic_dir} ({el['mesh']['cells']} substrate cells, h_min = {1e3 * el['mesh']['h_min_um']:g} nm, "
          f"band {1e3 * el['mesh']['band_um']:g} nm); rigid run {rigid_dir}")
    print(f"Punch E = {E / 1e3:g} GPa, nu = {punch_mat['nu']}, {H / b:g} b tall; substrate E = {sub_mat['E_MPa'] / 1e3:g} GPa, "
          f"nu = {sub_mat['nu']}; E*_substrate / E*_punch = {sub_mat['E_star_MPa'] / E_star:.4f}")
    # The rigid problem, penalty included, is linear in the substrate's modulus
    scale = sub_mat["E_MPa"] / rg["material"]["E_MPa"]
    if sub_mat["nu"] != rg["material"]["nu"]:
        scale = sub_mat["E_star_MPa"] / rg["material"]["E_star_MPa"]
        print(f"WARNING: the rigid run's substrate has nu = {rg['material']['nu']}; its loads are scaled by the "
              f"ratio of E*, {scale:.6g}, which is only approximate")
    elif scale != 1.0:
        print(f"Rigid loads scaled by the ratio of the substrate moduli, {scale:.6g} (exact)")

    rows = {}
    for punch in ("fp", "fec"):
        if punch not in el["results"]:
            continue
        R = b if punch == "fp" else b + H * np.tan(alpha)
        C_shaft = H / (np.pi * E * b * R)
        rigid = {round(1e3 * r["D_um"], 6): r for r in rg["results"][punch]}
        D_rigid = np.array([0.0, *[r["D_um"] for r in rg["results"][punch]]])
        F_rigid = scale * np.array([0.0, *[r["F_fem_uN"] for r in rg["results"][punch]]])
        print(f"\n{punch.upper()}: shaft compliance H / (pi E b R) = {C_shaft * 2 * b * sub_mat['E_star_MPa']:.4f}, "
              f"half-space tip {C_tip * 2 * b * sub_mat['E_star_MPa']:.4f}, both relative to the substrate's "
              f"half-space compliance 1 / (2 b E*)")
        for row in el["results"][punch]:
            D, F = row["D_um"], row["F_uN"]
            r = rigid.get(round(1e3 * D, 6))
            if r is None:
                raise KeyError(f"{punch} depth {1e3 * D:g} nm of the elastic run is not in the rigid run {rigid_dir}")
            F_r = scale * r["F_fem_uN"]
            # Reduced modulus: the substrate's FEM compliance in series with the punch's
            C_s = D / F_r
            rm_tip, rm_both = 1.0 / (1.0 + C_tip / C_s), 1.0 / (1.0 + (C_tip + C_shaft) / C_s)
            # Reciprocity: the rigid punch's ring forces against the elastic punch's shortening
            pr, pe = profile(rigid_dir, punch, D), profile(elastic_dir, punch, D)
            f_rigid = scale * pr["p_ring_MPa"] * pr["ring_area_um2"]
            c_rigid_rings = np.interp(pr["rho_ring_um"], pe["rho_ring_um"], pe["rise_um"])
            F_recip = F_r - (360.0 / el["geometry"]["sector_deg"]) * np.dot(f_rigid, c_rigid_rings) / D
            w0, c0, cb = row["indentation_axis_um"], row["shortening_axis_um"], row["shortening_edge_um"]
            c_mean, shaft = row["shortening_mean_um"], row["shaft_uniaxial_um"]
            F_at_w0 = np.interp(w0, D_rigid, F_rigid)              # the rigid punch at the axis indentation
            print(f"  D = {1e3 * D:6g} nm: F = {F / 1e3:9.4f} mN, F / F_rigid = {F / F_r:.5f} (reduced modulus "
                  f"{rm_tip:.5f}, with the shaft {rm_both:.5f}); reciprocity F_rigid - N sum F_k c_k / D: "
                  f"F / that - 1 = {F / F_recip - 1:+.1e}")
            print(f"    axis: w + c = {1e3 * w0:.3f} + {1e3 * c0:.3f} nm (D - w - c = {1e3 * (D - w0 - c0):.4f} nm); "
                  f"edge: w + c = {1e3 * row['indentation_edge_um']:.3f} + {1e3 * cb:.3f} nm; c(b) - c(0) = "
                  f"{1e3 * (cb - c0):.3f} nm; F / F_rigid(w(0)) = {F / F_at_w0:.5f}")
            print(f"    load-weighted shortening {1e3 * c_mean:.3f} nm = shaft {1e3 * shaft:.3f} nm + "
                  f"{(c_mean - shaft) / (F * C_tip):.4f} x half-space tip {1e3 * F * C_tip:.3f} nm; "
                  f"{row['coupling_iterations']} passes, {row['newton_iterations']} Newton its, "
                  f"{row['solve_time_s']:.0f} s")
            C = D * (1.0 - F / F_r) / F
            print(f"    series compliance D (1 - F / F_rigid) / F = {1e6 * C:.6f} nm/mN = shaft "
                  f"{1e6 * C_shaft:.6f} + {(C - C_shaft) / C_tip:.4f} x half-space tip {1e6 * C_tip:.6f}")
            if punch == "fec":
                # The rigid punch's edge grows about as D^2: interpolate its square root linearly
                edge = np.array([0.0, *[max(q["contact_edge_um"] - b, 0.0) for q in rg["results"][punch]]])
                D_same_load = np.interp(F, F_rigid, D_rigid)
                edge_same_load = np.interp(D_same_load, D_rigid, np.sqrt(edge)) ** 2
                print(f"    contact edge a - b = {1e3 * (row['contact_edge_um'] - b):.3f} nm (sd "
                      f"{1e3 * row['contact_edge_sd_um']:.3f}); rigid {1e3 * (r['contact_edge_um'] - b):.3f} nm at "
                      f"the same D, {1e3 * edge_same_load:.3f} nm at the same load (D = {1e3 * D_same_load:.1f} nm)")
            rows.setdefault(round(1e3 * D, 6), {})[punch] = (row, r)

    print("\nFEC / FP - 1 (%):     elastic, same D   rigid, same D   elastic, same w(0)")
    for D_nm, pair in rows.items():
        if len(pair) < 2:
            continue
        (ef, rf), (ec, rc) = pair["fp"], pair["fec"]
        same_w = (ec["F_uN"] / ec["indentation_axis_um"]) / (ef["F_uN"] / ef["indentation_axis_um"])
        print(f"  D = {D_nm:6g} nm: {100 * (ec['F_uN'] / ef['F_uN'] - 1):18.4f} "
              f"{100 * (rc['F_fem_uN'] / rf['F_fem_uN'] - 1):15.4f} {100 * (same_w - 1):20.4f}")


if __name__ == "__main__":
    main()
