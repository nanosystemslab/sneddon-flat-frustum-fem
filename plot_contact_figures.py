"""
Figures of one frustum_contact.py run against the handbook: displacement
profile, contact pressure, load-depth, FEC vs FP, and the combined paper figure.

Usage: python plot_contact_figures.py results_koa/mesh_h1_g0.3 --out-dir figures_contact
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import frustum_analytical as an

# Optional figure_style module (FIGURE_STYLE_DIR = its parent folder); else matplotlib defaults
try:
    if os.environ.get("FIGURE_STYLE_DIR"):
        sys.path.append(os.environ["FIGURE_STYLE_DIR"])
    from figure_style.style import apply_style, save_figure, get_colors, FONT_LABEL  # noqa: E402
except ImportError:
    TOL_COLORS = ["#0077BB", "#EE7733", "#009988", "#CC3311"]
    FONT_LABEL = 22

    def apply_style(use_tex=False):
        plt.rcParams["text.usetex"] = use_tex

    def get_colors(n=None):
        return [TOL_COLORS[i % len(TOL_COLORS)] for i in range(len(TOL_COLORS) if n is None else n)]

    def save_figure(fig, path, formats=None, dpi=400, close=True):
        for fmt in formats or ["pdf"]:
            fig.savefig(f"{path}.{fmt}", dpi=dpi, bbox_inches="tight")
        if close:
            plt.close(fig)

FONT_NOTE = 0.95 * FONT_LABEL   # labels drawn on the plots (were 0.7x, too small in print)
WHITE = dict(facecolor="white", edgecolor="none", pad=1.5)   # opaque backing, so text never sits on a line
_base_apply_style = apply_style


def apply_style(use_tex=True):
    """Shared style, all bold under LaTeX (bold mathtext would not fit the six-panel layout)."""
    _base_apply_style(use_tex=use_tex)
    if use_tex:
        plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
                             "text.latex.preamble": r"\AtBeginDocument{\bfseries\boldmath}"})


def scale_fonts(factor):
    """Multiply the style's font sizes by factor."""
    for key in ("font.size", "axes.labelsize", "axes.titlesize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
        if isinstance(plt.rcParams[key], (int, float)):
            plt.rcParams[key] = factor * plt.rcParams[key]
    plt.rcParams["legend.title_fontsize"] = plt.rcParams["legend.fontsize"]


STRAIN_1PCT_DEPTH_UM = 0.1685          # 1 % mean contact strain
EDGE_DISPLACEMENT_NM = (-30.0, 50.0)   # rho - b ranges of the panels across the flat edge
EDGE_PRESSURE_NM = (-30.0, 20.0)
EDGE_MARKER_NM = 2.5                   # FEM marker spacing across the edge (the run samples every 0.25 nm)
WIDE = dict(figsize=(16, 6.5), gridspec_kw={"width_ratios": [3, 2]})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Probe-scale figures of one frustum_contact.py run")
    parser.add_argument("run_dir", help="directory with simulation_parameters.json and the profile_*.npz files")
    parser.add_argument("--out-dir", default="figures_contact")
    parser.add_argument("--depth-nm", type=float, default=None,
                        help="depth of the profile figures (default: the deepest solved)")
    parser.add_argument("--no-tex", action="store_true", help="render text without LaTeX")
    return parser.parse_args(argv)


def load_summary(run_dir):
    with open(os.path.join(run_dir, "simulation_parameters.json")) as f:
        return json.load(f)


def profile_depth(summary, depth_nm):
    """Depth (um) of the profile figures: depth_nm if the run solved it, the deepest if None."""
    depths = [row["D_um"] for row in summary["results"]["fp"]]
    if depth_nm is None:
        return max(depths)
    match = [D for D in depths if np.isclose(1e3 * D, depth_nm)]
    if not match:
        raise ValueError(f"no profiles at {depth_nm:g} nm; the run solved "
                         f"{', '.join(f'{1e3 * D:g}' for D in depths)} nm")
    return match[0]


def load_profile(run_dir, punch, D_um):
    """Surface profiles of one punch at depth D_um, as frustum_contact.py saved them."""
    with np.load(os.path.join(run_dir, f"profile_{punch}_D{1e3 * D_um:g}nm.npz")) as data:
        return {key: data[key] for key in data.files}


def compare_punches(summary):
    """
    FEC/FP load ratio and area change per depth, FEM and handbook. Without a
    measured contact edge the FEM area change is the difference of the two
    areas on the same mesh, so the rim loss cancels.
    """
    b = summary["geometry"]["b_um"]
    fp, fec = summary["results"]["fp"], summary["results"]["fec"]

    def column(rows, key):
        return np.array([row[key] for row in rows])

    D = column(fp, "D_um")
    assert np.allclose(column(fec, "D_um"), D), "the punches were solved at different depths"
    if all("contact_edge_um" in row for row in fec):
        area_change = (column(fec, "contact_edge_um") / b)**2 - 1.0
    else:
        area_change = (column(fec, "contact_radius_um")**2 - column(fp, "contact_radius_um")**2) / b**2
    return {"D_um": D,
            "load_ratio_fem": column(fec, "F_fem_uN") / column(fp, "F_fem_uN") - 1.0,
            "load_ratio_handbook": column(fec, "F_analytical_uN") / column(fp, "F_analytical_uN") - 1.0,
            "area_change_fem": area_change,
            "area_change_handbook": (column(fec, "contact_radius_analytical_um") / b)**2 - 1.0}


def _geometry(summary):
    """b (um), alpha (rad) and E* (MPa) of a run."""
    g, m = summary["geometry"], summary["material"]
    return g["b_um"], np.radians(g["half_angle_deg"]), an.reduced_modulus(m["E_MPa"], m["nu"])


def analytical_displacement(punch, r, D, b, alpha):
    """Handbook downward surface displacement w(r) at depth D."""
    if punch == "fp":
        return an.fp_surface_displacement(r, D, b)
    return an.surface_displacement(r, an.radius_from_depth(D, b, alpha), b, alpha)


def analytical_pressure(punch, r, D, b, alpha, E_star):
    """Handbook contact pressure p(r) at depth D."""
    if punch == "fp":
        return an.fp_pressure(r, D, b, E_star)
    return an.pressure(r, an.radius_from_depth(D, b, alpha), b, alpha, E_star)


def series_styles():
    """The paper's series: FEM values as markers, analytical solutions as lines."""
    c = get_colors(4)
    return {"fp": {"fem": dict(ls="none", marker="*", ms=13, color=c[0], alpha=0.75, label="FP FEM"),
                   "analytical": dict(ls="-", lw=5.25, marker="^", ms=10, markevery=0.12, color=c[2],
                                      label="FP analytical")},
            "fec": {"fem": dict(ls="none", marker="s", ms=8, color=c[1], alpha=0.75, label="FEC FEM"),
                    "analytical": dict(ls="--", lw=5.25, marker="D", ms=9, markevery=0.12, color=c[3],
                                       label="FEC analytical")}}


def _panel(ax, letter):
    ax.text(0.02, 0.97, f"({letter})", transform=ax.transAxes, va="top", fontsize=FONT_LABEL, bbox=WHITE, zorder=10)
    ax.grid(True, alpha=0.3, which="both")


def _mark_depths(ax, summary):
    """Vertical lines at 1 % mean contact strain and the 5 % small-strain limit."""
    D_max = max(row["D_um"] for row in summary["results"]["fp"])
    limit = summary["small_strain"]["limit"]
    for D, text in ((STRAIN_1PCT_DEPTH_UM, r"$\varepsilon_\mathrm{m} = 1\%$"),
                    (summary["small_strain"]["D_limit_um"], rf"$\varepsilon_\mathrm{{m}} = {100 * limit:g}\%$")):
        if D <= D_max * (1 + 1e-3):
            ax.axvline(1e3 * D, color="k", ls=":", alpha=0.5)
            ax.text(1e3 * D, 0.13, f" {text}", transform=ax.get_xaxis_transform(), rotation=90,
                    ha="right", va="bottom", fontsize=FONT_NOTE, bbox=WHITE, zorder=10)


def _axes_pair(axes, **kw):
    """The two axes of a two-panel figure: new ones, or those given by a combined figure."""
    if axes is None:
        fig, axes = plt.subplots(1, 2, **kw)
        return fig, axes, True
    return axes[0].figure, axes, False


def plot_displacement(run_dir, summary, D, styles, axes=None, letters="ab"):
    b, alpha, _ = _geometry(summary)
    a = an.radius_from_depth(D, b, alpha)
    fig, (ax, ax_edge), own = _axes_pair(axes, **WIDE)
    r_line = np.linspace(0.0, 4.0 * b, 400)
    x_line = np.linspace(*EDGE_DISPLACEMENT_NM, 321)                  # rho - b (nm)
    for punch in ("fp", "fec"):
        profile = load_profile(run_dir, punch, D)
        r, uz = profile["r_um"], -1e3 * profile["w_um"]                # nm, upward positive
        x = 1e3 * (r - b)
        whole = (r <= 4.0 * b) & (np.abs(r - b) >= 0.05 * b)         # the samples crowded at the edge go to (b)
        edge = np.nonzero((x >= x_line[0]) & (x <= x_line[-1]))[0]
        grid = EDGE_MARKER_NM * np.arange(np.ceil(x[edge].min() / EDGE_MARKER_NM),
                                          np.floor(x[edge].max() / EDGE_MARKER_NM) + 1)
        edge = edge[np.unique(np.abs(x[edge][None, :] - grid[:, None]).argmin(axis=1))]   # nearest to each
        ax.plot(r_line, -1e3 * analytical_displacement(punch, r_line, D, b, alpha), **styles[punch]["analytical"])
        ax.plot(r[whole], uz[whole], **styles[punch]["fem"])
        ax_edge.plot(x_line, -1e3 * analytical_displacement(punch, b + 1e-3 * x_line, D, b, alpha),
                     **styles[punch]["analytical"])
        ax_edge.plot(x[edge], uz[edge], **styles[punch]["fem"])
    ax_edge.plot(x_line, -1e3 * (D - an.profile(b + 1e-3 * x_line, b, alpha)), color="0.45", lw=2.62, zorder=0)
    ax_edge.annotate("Frustum\nsurface", (30.0, -1e3 * D + 30.0 / np.tan(alpha)), xytext=(23.0, -1e3 * D + 55.0),
                     ha="right", va="center", fontsize=FONT_NOTE, color="0.3", bbox=WHITE, zorder=10,
                     arrowprops=dict(arrowstyle="-", color="0.45"))

    ax.axvline(b, color="k", ls=":", alpha=0.5)
    ax.set_xlim(0.0, 4.0 * b)
    ax.set_xlabel(r"Radial distance $\rho$ ($\mu$m)")
    ax.set_ylabel(r"Surface displacement $u_z$ (nm)")
    ax.legend(loc="lower right", title=rf"{200 * D / (np.pi * b):.0f}\% strain")
    _panel(ax, letters[0])
    for x_edge, text, y, va, ha in ((0.0, r"$\rho = b$ ", 0.94, "top", "right"),
                                    (1e3 * (a - b), rf"  $a - b = {1e3 * (a - b):.1f}$ nm", 0.06, "bottom", "left")):
        ax_edge.axvline(x_edge, color="k", ls=":", alpha=0.5)          # a - b sits below the curves, clear of the
        ax_edge.text(x_edge, y, text, transform=ax_edge.get_xaxis_transform(),   # frustum line at the top
                     ha=ha, va=va, fontsize=FONT_NOTE, bbox=WHITE, zorder=10)
    ax_edge.set_xlim(*EDGE_DISPLACEMENT_NM)
    ax_edge.set_ylim(-1e3 * D - 8.0, -1e3 * D + 75.0)
    ax_edge.set_xlabel(r"$\rho - b$ (nm)")
    ax_edge.set_ylabel(r"$u_z$ (nm)")
    _panel(ax_edge, letters[1])
    if own:
        fig.tight_layout()
    return fig


def plot_pressure(run_dir, summary, D, styles, axes=None, letters="ab"):
    b, alpha, E_star = _geometry(summary)
    a = an.radius_from_depth(D, b, alpha)
    fig, (ax, ax_edge), own = _axes_pair(axes, **WIDE)
    r_line = b * (1.0 - np.geomspace(1.0, 1e-5, 400))                # up to 0.1 nm short of the edge
    x_line = np.concatenate([-np.geomspace(-EDGE_PRESSURE_NM[0], 1e-3, 200),
                             np.geomspace(1e-3, EDGE_PRESSURE_NM[1], 200)])
    for punch in ("fp", "fec"):
        # Ring averages: the pointwise penalty pressure jumps with the cell-wise kappa
        profile = load_profile(run_dir, punch, D)
        r, p = profile["rho_ring_um"], profile["p_ring_MPa"]
        x = 1e3 * (r - b)
        positive = p > 0.0                                            # log axes: no rings past the contact
        whole = positive & (r < b) & (np.abs(r - b) >= 0.05 * b)
        edge = positive & (x >= EDGE_PRESSURE_NM[0]) & (x <= EDGE_PRESSURE_NM[1])
        ax.plot(r_line, analytical_pressure(punch, r_line, D, b, alpha, E_star), **styles[punch]["analytical"])
        ax.plot(r[whole], p[whole], **styles[punch]["fem"])
        p_line = analytical_pressure(punch, b + 1e-3 * x_line, D, b, alpha, E_star)
        shown = np.isfinite(p_line) & (p_line > 0.0)
        ax_edge.plot(x_line[shown], p_line[shown], **styles[punch]["analytical"])
        ax_edge.plot(x[edge], p[edge], **styles[punch]["fem"])

    ax.axvline(b, color="k", ls=":", alpha=0.5)
    ax.set_xlim(0.0, 1.02 * b)
    ax.set_yscale("log")
    ax.set_xlabel(r"Radial distance $\rho$ ($\mu$m)")
    ax.set_ylabel(r"Contact pressure $-\sigma_{zz}$ (MPa)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.06, 1.0), title=rf"{200 * D / (np.pi * b):.0f}\% strain")
    _panel(ax, letters[0])
    for x_edge, text, ha in ((0.0, r"$\rho = b$", "right"), (1e3 * (a - b), r" $\rho = a$", "left")):
        ax_edge.axvline(x_edge, color="k", ls=":", alpha=0.5)
        ax_edge.text(x_edge - (1.0 if ha == "right" else 0.0), 0.97, text, transform=ax_edge.get_xaxis_transform(),
                     ha=ha, va="top", fontsize=FONT_NOTE, bbox=WHITE, zorder=10)   # rho = b 1 nm left, off the FP spike
    ax_edge.set_xlim(*EDGE_PRESSURE_NM)
    ax_edge.set_yscale("log")
    ax_edge.set_xlabel(r"$\rho - b$ (nm)")
    ax_edge.set_ylabel(r"$-\sigma_{zz}$ (MPa)")
    _panel(ax_edge, letters[1])
    if own:
        fig.tight_layout()
    return fig


def plot_load_depth(summary, styles):
    b, alpha, E_star = _geometry(summary)
    D_max = max(row["D_um"] for row in summary["results"]["fp"])
    D_line = np.linspace(0.0, D_max, 200)
    F_line = {"fp": an.fp_force(D_line, b, E_star),
              "fec": np.array([an.force_from_radius(an.radius_from_depth(D, b, alpha), b, alpha, E_star)
                               for D in D_line])}
    fig, (ax, ax_err) = plt.subplots(1, 2, figsize=WIDE["figsize"])
    for punch in ("fp", "fec"):
        rows = summary["results"][punch]
        D = 1e3 * np.array([row["D_um"] for row in rows])
        ax.plot(1e3 * D_line, 1e-3 * F_line[punch], **styles[punch]["analytical"])
        ax.plot(D, 1e-3 * np.array([row["F_fem_uN"] for row in rows]), **styles[punch]["fem"])
        ax_err.plot(D, 100 * np.array([row["F_error_rel"] for row in rows]), **styles[punch]["fem"])
    ax.set_xlabel(r"Depth $D$ (nm)")
    ax.set_ylabel(r"Load $F$ (mN)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.09, 1.0))
    errors = 100 * np.array([row["F_error_rel"] for rows in summary["results"].values() for row in rows])
    ax_err.axhline(0.0, color="k", lw=1.75)
    ax_err.set_ylim(1.3 * min(errors.min(), 0.0), 1.3 * max(errors.max(), 0.0))
    ax_err.set_xlabel(r"Depth $D$ (nm)")
    ax_err.set_ylabel(r"$F_{\mathrm{FEM}}/F_{\mathrm{analytical}} - 1$ ($\%$)")
    for axis, letter in ((ax, "a"), (ax_err, "b")):
        axis.set_xlim(0.0, None)
        _mark_depths(axis, summary)
        _panel(axis, letter)
    fig.tight_layout()
    return fig


def plot_fec_vs_fp(summary, styles, axes=None, letters="ab"):
    b, alpha, E_star = _geometry(summary)
    comparison = compare_punches(summary)
    D_line = np.linspace(0.0, comparison["D_um"].max(), 201)[1:]
    a_line = np.array([an.radius_from_depth(D, b, alpha) for D in D_line])
    lines = {"area": (a_line / b)**2 - 1.0,
             "load": an.force_from_radius(a_line, b, alpha, E_star) / an.fp_force(D_line, b, E_star) - 1.0}
    fem = {"area": comparison["area_change_fem"], "load": comparison["load_ratio_fem"]}
    labels = {"area": r"$A_{\mathrm{FEC}}/A_{\mathrm{FP}} - 1$ ($\%$)",
              "load": r"$F_{\mathrm{FEC}}/F_{\mathrm{FP}} - 1$ ($\%$)"}
    fig, axes, own = _axes_pair(axes, figsize=WIDE["figsize"])
    for ax, key, letter in zip(axes, ("area", "load"), letters):
        ax.plot(1e3 * D_line, 100 * lines[key], **{**styles["fec"]["analytical"], "label": "analytical"})
        ax.plot(1e3 * comparison["D_um"], 100 * fem[key], **{**styles["fec"]["fem"], "label": "FEM"})
        ax.set_xlim(0.0, None)
        ax.set_ylim(0.0, None)
        ax.set_xlabel(r"Depth $D$ (nm)")
        ax.set_ylabel(labels[key])
        _mark_depths(ax, summary)
        _panel(ax, letter)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.09, 1.0))
    if own:
        fig.tight_layout()
    return fig


def plot_fem_vs_handbook(run_dir, summary, D, styles):
    """displacement_profile, contact_pressure and fec_vs_fp as one six-panel figure."""
    fig = plt.figure(figsize=(WIDE["figsize"][0], 3 * WIDE["figsize"][1]))
    grid = fig.add_gridspec(3, 10)
    rows = [[fig.add_subplot(grid[i, :6]), fig.add_subplot(grid[i, 6:])] for i in (0, 1)]
    rows.append([fig.add_subplot(grid[2, :5]), fig.add_subplot(grid[2, 5:])])
    plot_displacement(run_dir, summary, D, styles, axes=rows[0], letters="ab")
    plot_pressure(run_dir, summary, D, styles, axes=rows[1], letters="cd")
    plot_fec_vs_fp(summary, styles, axes=rows[2], letters="ef")
    fig.tight_layout()
    return fig


def main(argv=None):
    args = parse_args(argv)
    summary = load_summary(args.run_dir)
    D = profile_depth(summary, args.depth_nm)
    apply_style(use_tex=not args.no_tex)
    plt.rcParams["lines.linewidth"] = 2.1  # 1.75x the style default; lines print at ~0.25-0.35 scale
    plt.rcParams.update({"legend.frameon": True, "legend.framealpha": 1.0, "legend.facecolor": "white",
                         "legend.edgecolor": "none", "legend.fancybox": False})   # opaque legends over the grid
    if not args.no_tex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{bm}\renewcommand{\seriesdefault}{b}\boldmath"
    os.makedirs(args.out_dir, exist_ok=True)
    styles = series_styles()
    figures = {"displacement_profile": plot_displacement(args.run_dir, summary, D, styles),
               "contact_pressure": plot_pressure(args.run_dir, summary, D, styles),
               "load_depth": plot_load_depth(summary, styles),
               "fec_vs_fp": plot_fec_vs_fp(summary, styles),
               "fem_vs_handbook": plot_fem_vs_handbook(args.run_dir, summary, D, styles)}
    for name, fig in figures.items():
        save_figure(fig, os.path.join(args.out_dir, name), formats=["pdf", "png"])
        print(f"  {os.path.join(args.out_dir, name)}.pdf / .png")


if __name__ == "__main__":
    main()
