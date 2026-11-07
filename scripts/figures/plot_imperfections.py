"""
The figures on a real probe's departures from the ideal rigid, sharp, aligned punch:

  punch_height.pdf/png  diamond punch's load against its height on steel, from
                        figures_contact/punch_height_compliance.txt
  rounding.pdf/png      rounded edge: load change against the sharp flat punch, and the edge pressure,
                        from results_imperfect/round_*
  tilt.pdf/png          tilted face: load and contact area against the depth from first contact
                        (h_min = 16 nm), and the frustum's contact edge around the rim from the runs
                        at h_min <= 8 nm once they exist (edge_runs), from results_imperfect/tilt_*

Run from the repo root:
    python scripts/figures/plot_imperfections.py [--which punch_height,rounding,tilt] [--out-dir figures_contact]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors, FONT_LABEL  # noqa: E402

B, ALPHA, NU = 10.728, np.radians(30.0), 0.28
E_STAR = 200_000.0 / (1.0 - NU**2)
DEPTHS = (0.1685, 0.8425)
FONT_SMALL = round(0.8 * FONT_LABEL)


def summary(run):
    return json.loads((REPO / "results_imperfect" / run / "simulation_parameters.json").read_text())


PUNCH_HEIGHT_TABLE = REPO / "figures_contact" / "punch_height_compliance.txt"


def read_punch_height(path=PUNCH_HEIGHT_TABLE):
    """{(diamond E in GPa, punch): [(H/b, F/F_rigid on steel), ...]} from punch_height_compliance.py's table."""
    rows = {}
    material = None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"E = (\d+) GPa", line)
        if m:
            material = float(m.group(1))
        m = re.match(r"\s+(fp|fec)\s+H =\s+([\d.]+) b: C =\s+([\d.]+) nm/mN.*F/F_rigid on steel ([\d.]+)", line)
        if m:
            rows.setdefault((material, m.group(1)), []).append((float(m.group(2)), float(m.group(4))))
    return rows


def draw_punch_height(ax, path=PUNCH_HEIGHT_TABLE, letter=None):
    """The diamond punch's load against its height on steel, into ax; letter labels the panel."""
    colors = get_colors(4)
    for (mat, punch), pts in read_punch_height(path).items():
        H, ratio = np.array(pts).T
        color = colors[0] if punch == "fp" else colors[1]
        ls, marker = ("-", "*") if punch == "fp" else ("--", "s")
        alpha = 1.0 if mat == 1200.0 else 0.45
        name = "FP" if punch == "fp" else "FEC"
        ax.plot(H, ratio, ls=ls, marker=marker, ms=12, lw=3.5, color=color, alpha=alpha,
                label=rf"{name}, {mat:g} GPa")
    ax.set_xlabel(r"Punch height $H/b$")
    ax.set_ylabel(r"$F/F_\mathrm{rigid}$ at equal top displacement")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0.4, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=FONT_SMALL, frameon=False, loc="lower left")
    if letter is not None:
        ax.text(0.02, 0.97, f"({letter})", transform=ax.transAxes, va="top", fontsize=FONT_LABEL)


def plot_punch_height(out_dir):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    draw_punch_height(ax)
    save_figure(fig, str(Path(out_dir) / "punch_height"), formats=["pdf", "png"])


def finest_rounding_runs():
    """The finished run with the smallest h_min at each edge radius, {r_e in nm: run name}."""
    runs = {}
    for path in (REPO / "results_imperfect").glob("round_r*_h*/simulation_parameters.json"):
        m = re.fullmatch(r"round_r(\d+)_h(\d+)", path.parent.name)
        if m:
            rho, h = int(m.group(1)), int(m.group(2))
            if rho not in runs or h < runs[rho][0]:
                runs[rho] = (h, path.parent.name)
    return {rho: run for rho, (_, run) in runs.items()}


def edge_runs(results=REPO / "results_imperfect", max_h_nm=8):
    """
    For the frustum's contact edge around the rim: the finished tilted run with the smallest
    h_min at each tilt, among runs at h_min <= max_h_nm with a profile at 842.5 nm, {tilt: run name}.
    The flank contact there is about 11 nm, which coarser meshes do not resolve. Runs from
    edge search version 1 (no "edge_search" key) could miss a flank strip, so they are left out.
    A folder tilt_*deg_h*_edge is a frustum-only rerun on that mesh, kept beside the old run.
    """
    runs = {}
    for path in Path(results).glob("tilt_*deg_h*"):
        m = re.fullmatch(r"tilt_([\d.]+)deg_h(\d+)(?:_edge)?", path.name)
        if not m or float(m.group(1)) == 0.0 or int(m.group(2)) > max_h_nm:
            continue
        summary = path / "simulation_parameters.json"
        if not summary.exists() or not (path / "profile_fec_D842.5nm.npz").exists():
            continue
        if json.loads(summary.read_text()).get("edge_search", 1) < 2:
            continue
        deg, h = float(m.group(1)), int(m.group(2))
        if deg not in runs or h < runs[deg][0]:
            runs[deg] = (h, path.name)
    return {deg: name for deg, (_, name) in sorted(runs.items())}


def aligned_edge_run(name, results=REPO / "results_imperfect"):
    """The aligned half model on the same mesh as the tilted run name, of the same folder kind,
    if it finished with edge search version 2 and has a profile at 842.5 nm; else None."""
    m = re.fullmatch(r"tilt_[\d.]+deg_h(\d+)(_edge)?", name)
    path = Path(results) / f"tilt_0deg_h{m.group(1)}{m.group(2) or ''}"
    summary = path / "simulation_parameters.json"
    if not summary.exists() or not (path / "profile_fec_D842.5nm.npz").exists():
        return None
    return path.name if json.loads(summary.read_text()).get("edge_search", 1) >= 2 else None


def edge_label(deg, name):
    """Legend label of an edge curve: the tilt and the run's h_min, e.g. '$1^\\circ$, 4 nm'."""
    h_nm = re.fullmatch(r"tilt_[\d.]+deg_h(\d+)(?:_edge)?", name).group(1)
    return rf"${deg:g}^\circ$, {h_nm} nm"


def plot_rounding(out_dir):
    colors = get_colors(4)
    fig, (ax, ax_p) = plt.subplots(1, 2, figsize=(16, 6.5))
    rho_nm = np.geomspace(10.0, 1000.0, 41)
    for D, ls, tag in zip(DEPTHS, ("--", "-"), ("1 %", "5 %")):
        for alpha, color, name in ((0.0, colors[0], "FP"), (ALPHA, colors[1], "FEC")):
            ref = [100.0 * an.rounded_solution_at_depth(D, B, alpha, 1e-3 * r, E_STAR)["F_ratio_minus_1"] for r in rho_nm]
            ax.plot(rho_nm, ref, ls=ls, lw=3.5, color=color, label=rf"{name}, $\varepsilon_\mathrm{{m}} = {tag[:-2]}\%$")
    for run in finest_rounding_runs().values():
        s = summary(run)
        rho = 1e3 * s["imperfection"]["rounding_um"]
        base = {r["D_um"]: r["F_fem_uN"] for r in s["results"]["fp_sharp"]}
        for name, color, marker in (("fp", colors[0], "o"), ("fec", colors[1], "s")):
            for row in s["results"][name]:
                if abs(row["D_um"] - DEPTHS[0]) < 1e-6:
                    ax.plot(rho, 100.0 * (row["F_fem_uN"] / base[row["D_um"]] - 1.0), marker, color=color, ms=10, mfc="white", zorder=5)
                elif abs(row["D_um"] - DEPTHS[1]) < 1e-6:
                    ax.plot(rho, 100.0 * (row["F_fem_uN"] / base[row["D_um"]] - 1.0), marker, color=color, ms=10, zorder=5)
    ax.axhline(100.0 * an.solution_at_depth(DEPTHS[1], B, ALPHA, 200_000.0, NU)["F_ratio_minus_1"], color="k", ls=":", lw=2.62)
    ax.text(11.0, 0.05, r"sharp flank, $\varepsilon_\mathrm{m} = 5\%$", fontsize=FONT_SMALL, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
    ax.set_yticks([-10.0, -1.0, -0.1, -0.01, 0.0, 0.01, 0.1])
    ax.set_yticklabels(["$-10$", "$-1$", "$-0.1$", "$-0.01$", "0", "0.01", "0.1"])
    ax.set_ylim(-12.0, 0.5)
    ax.set_xlabel(r"Edge radius (nm)")
    ax.set_ylabel(r"$F/F_\mathrm{FP,\,sharp} - 1$ (\%)" if plt.rcParams["text.usetex"] else r"$F/F_\mathrm{FP,\,sharp} - 1$ (%)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=FONT_SMALL, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 0.79), ncol=2, columnspacing=0.8, handlelength=1.4, handletextpad=0.4)
    ax.text(0.97, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top", fontsize=FONT_LABEL)

    D = DEPTHS[1]
    x = np.linspace(-400.0, 60.0, 921)
    r = B + 1e-3 * x
    ax_p.plot(x[r < B], an.fp_pressure(r[r < B], D, B, E_STAR) / E_STAR, color="k", lw=2.62, ls=":", label="sharp FP")
    for rho, color, ls in ((100.0, colors[1], "-"), (500.0, colors[2], "-")):
        for alpha, style in ((ALPHA, ls),):
            a = an.rounded_radius_from_depth(D, B, alpha, 1e-3 * rho)
            inside = r <= a
            p = np.array([an.rounded_pressure(v, a, B, alpha, 1e-3 * rho, E_STAR) for v in r[inside]])
            ax_p.plot(x[inside], p / E_STAR, color=color, lw=3.5, ls=style, label=f"FEC, {rho:g} nm edge")
    finest = finest_rounding_runs()
    for rho, color in ((100, colors[1]), (500, colors[2])):
        path = REPO / "results_imperfect" / finest.get(rho, "none") / f"profile_fec_D{1e3 * D:g}nm.npz"
        if path.exists():
            data = np.load(path)
            xn = 1e3 * (data["nodes_um"] - B)
            keep = (xn > -400.0) & (xn < 60.0)
            ax_p.plot(xn[keep], data["p_ring_MPa"][keep] / E_STAR, "s", color=color, ms=7, mfc="white", zorder=4)
            # The FEM pressures are hat-weighted ring averages; the MDR's averages over the same
            # rings are what they should match, most visibly where a ring straddles the contact edge
            a = an.rounded_radius_from_depth(D, B, ALPHA, 1e-3 * rho)
            p_mdr = lambda v: np.array([an.rounded_pressure(t, a, B, ALPHA, 1e-3 * rho, E_STAR) if t < a else 0.0
                                        for t in np.atleast_1d(v)])
            ring = an.ring_average(p_mdr, data["nodes_um"])
            ax_p.plot(xn[keep], ring[keep] / E_STAR, "x", color="k", ms=6, mew=2.1, zorder=5)
    ax_p.plot([], [], "s", color="0.4", ms=7, mfc="white", label="FEM, ring averages")
    ax_p.plot([], [], "x", color="k", ms=6, mew=2.1, label="MDR, same rings")
    ax_p.set_xlim(-400.0, 60.0)
    ax_p.set_ylim(0.0, 0.55)
    ax_p.set_xlabel(r"$\rho - b$ (nm)")
    ax_p.set_ylabel(r"Contact pressure $p/E^*$")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(fontsize=FONT_SMALL, frameon=False, loc="upper left")
    ax_p.text(0.97, 0.95, "(b)", transform=ax_p.transAxes, ha="right", va="top", fontsize=FONT_LABEL)
    fig.tight_layout()
    save_figure(fig, str(Path(out_dir) / "rounding"), formats=["pdf", "png"])


def plot_tilt(out_dir):
    colors = get_colors(6)
    edges = edge_runs()
    if edges:
        fig, (ax, ax_a, ax_e) = plt.subplots(1, 3, figsize=(20, 6.2))
    else:
        fig, (ax, ax_a) = plt.subplots(1, 2, figsize=(14, 6.2))
    base = summary("tilt_0deg_h16")
    k = {name: np.mean([r["F_fem_uN"] / r["D_um"] for r in rows]) for name, rows in base["results"].items()}
    k = k["fp"]
    eta = np.linspace(3.0, 30.0, 200)
    ax.plot(eta, 1.0 - 1.0 / eta, color="k", lw=3.5, label=r"load, $1 - b\tan\theta/h$")
    eta_full = r"begins at $h = 3b\tan\theta$"
    ax.axvline(3.0, color="k", ls=":", lw=2.1, label=eta_full)
    ax_a.axvline(3.0, color="k", ls=":", lw=2.1, label=eta_full)
    markers = {0.27: "o", 0.5: "s", 1.0: "D", 2.0: "^", 3.0: "v"}
    for i, deg in enumerate((0.27, 0.5, 1.0, 2.0, 3.0)):
        s = summary(f"tilt_{deg:g}deg_h16")
        unit = B * np.tan(np.radians(deg))
        rows = s["results"]["fp"]
        e = np.array([r["h_first_contact_um"] / unit for r in rows])
        ax.plot(e, [r["F_fem_uN"] / (k * r["h_first_contact_um"]) for r in rows], markers[deg], color=colors[i], ms=10, label=rf"${deg:g}^\circ$")
        ax_a.plot(e, [r["contact_area_rel"] for r in rows], markers[deg], color=colors[i], ms=10)
        if deg in edges:
            data = np.load(REPO / "results_imperfect" / edges[deg] / "profile_fec_D842.5nm.npz")
            ax_e.plot(np.degrees(data["edge_theta_rad"]), 1e3 * (data["edge_um"] - B), color=colors[i], lw=3.5,
                      label=edge_label(deg, edges[deg]))
            phi = np.radians(np.linspace(0.0, 180.0, 91))
            est = np.array([1e3 * an.tilted_flank_width(p, DEPTHS[1], np.radians(deg), B, ALPHA) for p in phi])
            ax_e.plot(np.degrees(phi), est, color=colors[i], lw=2.1, ls="--")
    for name in sorted({aligned_edge_run(n) for n in edges.values()} - {None}):
        data = np.load(REPO / "results_imperfect" / name / "profile_fec_D842.5nm.npz")
        ax_e.plot(np.degrees(data["edge_theta_rad"]), 1e3 * (data["edge_um"] - B), color="0.55", lw=2.62,
                  label=edge_label(0.0, name), zorder=1)
        ax_e.axhline(1e3 * an.tilted_flank_width(0.0, DEPTHS[1], 0.0, B, ALPHA), color="0.55", lw=2.1, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 30.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"$h/(b\tan\theta)$")
    ax.set_ylabel(r"$F/(2E^*b\,h)$")
    ax.grid(True, alpha=0.3, which="both")
    handles, labels = ax.get_legend_handles_labels()
    lines = [i for i, h in enumerate(handles) if not h.get_marker() or h.get_marker() == "None"]
    tilts = [i for i in range(len(handles)) if i not in lines]
    leg = ax.legend([handles[i] for i in tilts], [labels[i] for i in tilts], fontsize=FONT_SMALL, frameon=False, loc="upper left")
    ax.add_artist(leg)  # tilt markers upper left, the two lines lower right
    ax.legend([handles[i] for i in lines], [labels[i] for i in lines], fontsize=FONT_SMALL, frameon=False,
              loc="lower left", bbox_to_anchor=(0.48, 0.12), handlelength=1.6, title="full contact",
              title_fontsize=FONT_SMALL, alignment="left")  # left edge right of the dotted line
    ax.text(0.97, 0.06, "(a)", transform=ax.transAxes, ha="right", fontsize=FONT_LABEL)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.4, 30.0)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_xlabel(r"$h/(b\tan\theta)$")
    ax_a.set_ylabel(r"Contact area$/\pi b^2$")
    ax_a.grid(True, alpha=0.3, which="both")
    ax_a.legend(fontsize=FONT_SMALL, frameon=False, loc="center left", bbox_to_anchor=(0.48, 0.5), handlelength=1.6,
                title="full contact", title_fontsize=FONT_SMALL, alignment="left")
    ax_a.text(0.97, 0.06, "(b)", transform=ax_a.transAxes, ha="right", fontsize=FONT_LABEL)
    if edges:
        ax_e.set_xlabel(r"Azimuth from the leading edge, $\varphi$ ($^\circ$)")
        ax_e.set_ylabel(r"FEC contact edge $a(\varphi) - b$ (nm)")
        ax_e.set_xlim(0.0, 180.0)
        ax_e.set_ylim(-5.0, 30.0)
        ax_e.grid(True, alpha=0.3)
        ax_e.plot([], [], color="0.3", lw=2.1, ls="--", label="estimate")  # legend proxy for the dashed lines
        ax_e.legend(fontsize=FONT_SMALL, frameon=False, loc="upper right")
        ax_e.text(0.03, 0.93, "(c)", transform=ax_e.transAxes, fontsize=FONT_LABEL)
    fig.tight_layout()
    save_figure(fig, str(Path(out_dir) / "tilt"), formats=["pdf", "png"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", default="punch_height,rounding,tilt")
    parser.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    parser.add_argument("--no-tex", action="store_true")
    args = parser.parse_args()
    apply_style(use_tex=not args.no_tex)
    plt.rcParams["lines.linewidth"] = 2.1  # 1.75x the style default; lines print at ~0.25-0.35 scale
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for name in args.which.split(","):
        {"punch_height": plot_punch_height, "rounding": plot_rounding, "tilt": plot_tilt}[name](args.out_dir)


if __name__ == "__main__":
    main()
