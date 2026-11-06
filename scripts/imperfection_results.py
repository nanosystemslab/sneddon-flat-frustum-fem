"""
Collect the rounded-edge and tilted-punch runs in results_imperfect/ next to the
analytical values, in figures_contact/imperfection_fem.txt. Run from the repo root:

    python scripts/imperfection_results.py

Rounding is read against the sharp flat punch built into the same run, so the domain error
(about +0.9 % at L = 100 b) cancels. Tilt is read against the aligned half model with the
same arguments, and, through h, against the depth an instrument reads from first contact.
Gmsh can build a slightly different mesh from the same arguments on different nodes, so
pairs of separate runs are checked with same_mesh(); a pair on different meshes is marked
"*" (its ratios then carry a mesh-to-mesh offset of order 1e-5).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402

B, ALPHA, NU = 10.728, np.radians(30.0), 0.28
E_STAR = 200_000.0 / (1.0 - NU**2)
RESULTS = REPO / "results_imperfect"


def load(name):
    path = RESULTS / name / "simulation_parameters.json"
    return json.loads(path.read_text()) if path.exists() else None


def same_mesh(a, b):
    """Whether two loaded simulation_parameters.json were solved on the same mesh (cell and dof counts)."""
    return all(a["mesh"][k] == b["mesh"][k] for k in ("cells", "dofs"))


def row_at(rows, D_nm):
    for row in rows:
        if abs(1e3 * row["D_um"] - D_nm) < 1e-6:
            return row
    return None


def rounding_section():
    out = ["Rounded edge: load against the sharp flat punch on the same mesh (%), and the frustum's contact radius",
           "  r_e   h_min   cells    D     FP FEM   FP MDR  |  FEC FEM  FEC MDR | a-b FEM (rays)  a-b MDR | area FEM  area MDR   Newton"]
    names = []
    for path in RESULTS.glob("round_r*_h*"):
        m = re.fullmatch(r"round_r(\d+)_h(\d+)", path.name)
        if m:
            names.append((int(m.group(1)), -int(m.group(2)), path.name))
    for rho_nm, _, name in sorted(names):
        s = load(name)
        if s is None:
            continue
        rho = 1e-3 * rho_nm
        for D_nm in (168.5, 300.0, 500.0, 700.0, 842.5):
            base, fp, fec = (row_at(s["results"].get(k, []), D_nm) for k in ("fp_sharp", "fp", "fec"))
            if base is None or fp is None or fec is None:
                continue
            D = 1e-3 * D_nm
            ref_fp = an.rounded_solution_at_depth(D, B, 0.0, rho, E_STAR)
            ref_fec = an.rounded_solution_at_depth(D, B, ALPHA, rho, E_STAR)
            d_fp = 100.0 * (fp["F_fem_uN"] / base["F_fem_uN"] - 1.0)
            d_fec = 100.0 * (fec["F_fem_uN"] / base["F_fem_uN"] - 1.0)
            edge = 1e3 * (fec["edge_mean_um"] - B) if fec["edge_mean_um"] is not None else float("nan")
            out.append(f"{rho_nm:5d} {1e3*s['mesh']['h_min_um']:6.0f} {s['mesh']['cells']:8d} {D_nm:6.1f} "
                       f"{d_fp:+8.3f} {100*ref_fp['F_ratio_minus_1']:+8.3f}  | {d_fec:+8.3f} {100*ref_fec['F_ratio_minus_1']:+8.3f} | "
                       f"{edge:+9.2f}      {1e3*(ref_fec['a']-B):+8.2f} | {100*(fec['contact_area_rel']-1):+8.3f} {100*ref_fec['area_change']:+8.3f}"
                       f"   {fp['newton_iterations']:3d}/{fec['newton_iterations']:3d}")
    return out


def tilt_section():
    out = ["", "Tilted punch: eta = h / (b tan theta), with h the depth from first contact. k_0 = load per depth of the aligned FP"
           " run with the same arguments (* = on a different mesh, or no such run: then the k columns are nan)",
           " theta  h_min punch     D       h     eta  F/(k_0 h)  1-1/eta  F/F_aligned(D)  M/M_full  area/pi b^2  edge lead  edge side  edge trail  est lead/side/trail  Newton"]
    names = []
    for path in RESULTS.glob("tilt_*deg_h*"):
        m = re.fullmatch(r"tilt_([\d.]+)deg_h(\d+)(_g[\d.]+)?", path.name)
        if m and float(m.group(1)) > 0.0:
            names.append((float(m.group(1)), -int(m.group(2)), m.group(3) or "", path.name))
    for deg, h_neg, suffix, name in sorted(names):
        s = load(name)
        base = load(f"tilt_0deg_h{-h_neg}{suffix}")
        if s is None:
            continue
        # No aligned run on this mesh (the G = 0.15 grading): the area, moment and edges still print, the loads do not
        mark = " " if base is not None and same_mesh(s, base) else "*"
        theta = np.radians(deg)
        unit = B * np.tan(theta)
        k = np.mean([r["F_fem_uN"] / r["D_um"] for r in base["results"]["fp"]]) if base is not None else float("nan")
        for punch in ("fp", "fec"):
            for r in s["results"].get(punch, []):
                h = r["h_first_contact_um"]
                eta = h / unit
                full = 1.0 - 1.0 / eta if eta >= 3.0 else float("nan")
                ratio_D = r["F_fem_uN"] / (k * r["D_um"]) if r["D_um"] > 0.0 else float("nan")
                moment = r["M_fem_uNum"] / an.tilted_fp_moment(theta, B, E_STAR)
                data = np.load(RESULTS / name / f"profile_{punch}_D{1e3*r['D_um']:g}nm.npz")
                edge = 1e3 * (data["edge_um"] - B)
                side = float(np.interp(90.0, np.degrees(data["edge_theta_rad"]), edge))
                est = [1e3 * an.tilted_flank_width(p, r["D_um"], theta, B, ALPHA) for p in (0.0, 0.5 * np.pi, np.pi)]
                out.append(f"{deg:6.2f}{mark}{-h_neg:4d}{suffix:6s} {punch:4s} {1e3*r['D_um']:7.1f} {1e3*h:7.1f} {eta:6.2f} {r['F_fem_uN']/(k*h):9.4f} {full:8.4f} "
                           f"{ratio_D:12.4f} {moment:15.4f} {r['contact_area_rel']:13.4f} {edge[0]:+9.1f} {side:+9.1f} {edge[-1]:+10.1f}"
                           f"   {est[0]:6.1f}/{est[1]:5.1f}/{est[2]:5.1f}  {r['newton_iterations']:3d}")
    return out


def tilted_ratio_section():
    out = ["", "FEC/FP - 1 at equal centre depth (%), tilted and aligned on the same mesh, and the aligned handbook value"]
    for path in sorted(RESULTS.glob("tilt_*deg_h*")):
        s = load(path.name)
        if s is None or "fec" not in s["results"] or "fp" not in s["results"]:
            continue
        for D_nm in (168.5, 500.0, 842.5):
            fp, fec = row_at(s["results"]["fp"], D_nm), row_at(s["results"]["fec"], D_nm)
            if fp is None or fec is None:
                continue
            ref = an.solution_at_depth(1e-3 * D_nm, B, ALPHA, 200_000.0, NU)["F_ratio_minus_1"]
            out.append(f"  {path.name:24s} D = {D_nm:6.1f}: {100*(fec['F_fem_uN']/fp['F_fem_uN']-1):+8.4f}   (handbook aligned {100*ref:+.4f})")
    return out


def stiffness(rows):
    """Load per centre depth, averaged over the rows of an aligned sharp flat punch."""
    return np.mean([r["F_fem_uN"] / r["D_um"] for r in rows if r["D_um"] > 0.0])


def composite_additivity(composite, rounding, tilt, aligned):
    """Whether rounding and tilt add, at equal centre depth. Each run is a loaded
    simulation_parameters.json: the combined punch (with its sharp aligned FP as fp_sharp),
    the rounded aligned punch (with fp_sharp), the sharp tilted punch, and the sharp aligned
    half model of the tilt runs. Returns, per punch and depth present in all four, the
    combined change F/(k D) - 1, the rounding's F/F_sharp - 1, the tilt's F/(k_0 D) - 1, the
    cone's own change (the aligned sharp FEC against the aligned FP, zero for the FP), and the
    combined change minus the sum, (1 + rounding)(1 + tilt)/(1 + cone) - 1: the rounding and
    the tilt of the frustum both carry the cone, which the sum counts once."""
    k = stiffness(composite["results"]["fp_sharp"])
    k0 = stiffness(aligned["results"]["fp"])
    out = []
    for punch in ("fp", "fec"):
        for r in composite["results"].get(punch, []):
            D_nm = 1e3 * r["D_um"]
            if r["D_um"] <= 0.0:
                continue
            rr = row_at(rounding["results"].get(punch, []), D_nm)
            rb = row_at(rounding["results"].get("fp_sharp", []), D_nm)
            tr = row_at(tilt["results"].get(punch, []), D_nm)
            ar = row_at(aligned["results"].get(punch, []), D_nm)
            af = row_at(aligned["results"].get("fp", []), D_nm)
            if rr is None or rb is None or tr is None or (punch != "fp" and (ar is None or af is None)):
                continue
            combined = r["F_fem_uN"] / (k * r["D_um"]) - 1.0
            rho = rr["F_fem_uN"] / rb["F_fem_uN"] - 1.0
            tau = tr["F_fem_uN"] / (k0 * tr["D_um"]) - 1.0
            cone = 0.0 if punch == "fp" else ar["F_fem_uN"] / af["F_fem_uN"] - 1.0
            out.append({"punch": punch, "D_nm": D_nm, "h_nm": 1e3 * r["h_first_contact_um"],
                        "composite": combined, "rounding": rho, "tilt": tau, "cone": cone,
                        "difference": combined - ((1.0 + rho) * (1.0 + tau) / (1.0 + cone) - 1.0)})
    return out


def composite_section():
    out = ["", "Rounded and tilted together, against the sharp aligned FP on the same mesh: at equal centre depth, and from first contact"]
    for path in sorted(RESULTS.glob("composite_*")):
        s = load(path.name)
        if s is None:
            continue
        k = stiffness(s["results"]["fp_sharp"])
        for punch in ("fp", "fec"):
            for r in s["results"].get(punch, []):
                if r["D_um"] <= 0.0:
                    continue
                h = r["h_first_contact_um"]
                out.append(f"  {path.name:28s} {punch:4s} D = {1e3*r['D_um']:6.1f} h = {1e3*h:7.1f}: F/(k D) - 1 = {100*(r['F_fem_uN']/(k*r['D_um'])-1):+7.3f} %, "
                           f"F/(k h) - 1 = {100*(r['F_fem_uN']/(k*h)-1):+7.3f} %, area/pi b^2 = {r['contact_area_rel']:.4f}")
    out += ["", "Do they add? At equal centre depth (%), against the rounding alone and the tilt alone on the same h_min"
            " (* = the tilt and aligned runs are on different meshes)",
            "  run                          punch     D       h   combined  rounding    tilt    cone   combined - sum"]
    for path in sorted(RESULTS.glob("composite_*")):
        m = re.fullmatch(r"composite_([\d.]+)deg_r(\d+)_h(\d+)", path.name)
        if not m:
            continue
        deg, r_nm, h_nm = m.groups()
        runs = (load(path.name), load(f"round_r{r_nm}_h{h_nm}"), load(f"tilt_{deg}deg_h{h_nm}"), load(f"tilt_0deg_h{h_nm}"))
        if any(s is None for s in runs):
            continue
        mark = " " if same_mesh(runs[2], runs[3]) else "*"
        for row in composite_additivity(*runs):
            out.append(f" {mark}{path.name:28s} {row['punch']:4s} {row['D_nm']:6.1f} {row['h_nm']:7.1f} {100*row['composite']:+9.3f} "
                       f"{100*row['rounding']:+9.3f} {100*row['tilt']:+8.3f} {100*row['cone']:+7.3f} {100*row['difference']:+12.3f}")
    return out


def edge_ring_change(aligned, tilted, deg, D_um):
    """
    The frustum's contact edge around the rim, per ray: the tilted ring, its estimate
    an.tilted_flank_width, and the tilt's change, tilted minus aligned ring on the same mesh,
    against the estimate's change. A mesh reads the flank strip short by about the same
    amount on both rings, so the change is what it resolves. aligned and tilted are the
    loaded profile_fec_D*.npz of the aligned and tilted runs at centre depth D_um, on the same rays.
    """
    phi = np.asarray(tilted["edge_theta_rad"])
    if phi.shape != np.shape(aligned["edge_theta_rad"]) or not np.allclose(phi, aligned["edge_theta_rad"]):
        raise ValueError("the aligned and tilted rings are on different rays")
    est0 = 1e3 * an.tilted_flank_width(0.0, D_um, 0.0, B, ALPHA)
    out = []
    for p, a, t in zip(phi, 1e3 * (np.asarray(aligned["edge_um"]) - B), 1e3 * (np.asarray(tilted["edge_um"]) - B)):
        est = 1e3 * an.tilted_flank_width(p, D_um, np.radians(deg), B, ALPHA)
        out.append({"phi_deg": np.degrees(p), "aligned_nm": a, "tilted_nm": t, "estimate_nm": est,
                    "change_fem_nm": t - a, "change_estimate_nm": est - est0})
    return out


TILT_RUN = re.compile(r"tilt_([\d.]+)deg_h(\d+)(_edge)?")


def aligned_run(name):
    """The aligned half model on the same mesh as the tilted run name, of the same folder kind
    (tilt_*deg_h*_edge are frustum-only reruns), or None when name is not a plain tilted run."""
    m = TILT_RUN.fullmatch(name)
    return f"tilt_0deg_h{m.group(2)}{m.group(3) or ''}" if m else None


def edge_section(D_nm=842.5, max_h_nm=8):
    """The tilt's change of the contact edge, by 30-degree sector, for the tilted runs at
    h_min <= max_h_nm whose run and aligned run both used edge search version 2."""
    out = ["", f"Frustum's contact edge around the rim at D = {D_nm} nm, beyond the rim (nm): tilted against aligned on the same mesh",
           "  run                     sector    aligned  tilted  estimate | change: FEM  estimate"]
    for path in sorted(RESULTS.glob("tilt_*deg_h*")):
        m = TILT_RUN.fullmatch(path.name)
        if not m or float(m.group(1)) == 0.0 or int(m.group(2)) > max_h_nm:
            continue
        deg = float(m.group(1))
        aligned_dir = RESULTS / aligned_run(path.name)
        names = [d / f"profile_fec_D{D_nm:g}nm.npz" for d in (aligned_dir, path)]
        sums = [load(d.name) for d in (aligned_dir, path)]
        if any(s is None or s.get("edge_search", 1) < 2 for s in sums) or not all(n.exists() for n in names):
            continue
        if not same_mesh(*sums):
            out.append(f"  {path.name:22s} skipped: its aligned run is on a different mesh")
            continue
        rows = edge_ring_change(np.load(names[0]), np.load(names[1]), deg, 1e-3 * D_nm)
        phi = np.array([r["phi_deg"] for r in rows])
        for lo in range(0, 180, 30):
            sel = [r for r, p in zip(rows, phi) if lo <= p < lo + 30]
            if sel:
                mean = {k: np.mean([r[k] for r in sel]) for k in sel[0]}
                out.append(f"  {path.name:22s} {lo:3d}-{lo + 30:3d}  {mean['aligned_nm']:8.2f} {mean['tilted_nm']:7.2f} {mean['estimate_nm']:9.2f} |"
                           f" {mean['change_fem_nm']:+10.2f} {mean['change_estimate_nm']:+9.2f}")
        inside = phi[[r["tilted_nm"] < 0.0 for r in rows]]
        if inside.size:
            out.append(f"  {path.name:22s} rays with the edge inside the rim: {inside.min():.1f}-{inside.max():.1f} deg ({inside.size} of {phi.size})")
    return out


def main():
    lines = rounding_section() + tilt_section() + tilted_ratio_section() + composite_section() + edge_section()
    text = "\n".join(lines) + "\n"
    print(text)
    out = REPO / "figures_contact"
    out.mkdir(exist_ok=True)
    (out / "imperfection_fem.txt").write_text(text)


if __name__ == "__main__":
    main()
