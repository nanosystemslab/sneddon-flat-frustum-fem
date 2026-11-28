"""
Mesh convergence of the frustum at one depth: contact edge a - b and F_FEC/F_FP - 1 against h_min, with power-law limits and the handbook at D and at the FEM-load-equivalent depth D (1 + e_FP).

Usage (from the repo root):
    python scripts/figures/plot_convergence.py [results_koa] [--out-dir figures_contact] [--depth-nm 842.5]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import analyze_convergence as ac  # noqa: E402
import frustum_analytical as an  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors, scale_fonts, FONT_LABEL  # noqa: E402

FONT_SCALE = 1.3                        # this figure's text prints larger than the style's
FONT_LEGEND = round(0.82 * FONT_LABEL)  # legend and title at the style's size
FONT_LABEL = FONT_SCALE * FONT_LABEL


def short(label):
    """A family's name in the panel notes, where the legend has already spelled it out."""
    return label.replace(" of fine elements", "")

FONT_SMALL = round(0.82 * FONT_LABEL)
H_MAX_NM = 4.0
FAMILIES = (("no strip", ac.MESH, 0, "o"), ("12 nm strip of fine elements", ac.BAND, 1, "s"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results", nargs="?", default=str(REPO / "results_koa"))
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--depth-nm", type=float, default=None, help="default: the small-strain limit")
    return p.parse_args(argv)


def handbook(D, b, alpha):
    """a - b (nm) and F_FEC/F_FP - 1 (%) at depth D (um)."""
    a = an.radius_from_depth(D, b, alpha)
    return 1e3 * (a - b), 100 * (an.force_from_radius(a, b, alpha, 1.0) / an.fp_force(D, b, 1.0) - 1)


def finest(h, *values):
    keep = h <= 1e-3 * H_MAX_NM * (1 + 1e-9)
    return (1e3 * h[keep], *(v[keep] for v in values))


def with_limit(ax, h_nm, y, color, marker):
    """Power law through the finest three levels, drawn to its limit at h = 0."""
    limit, p = ac.power_law_limit(h_nm[-3:], y[-3:])
    C = (y[-1] - limit) / h_nm[-1]**p
    hh = np.linspace(0.0, h_nm[0], 200)
    ax.plot(hh, limit + C * hh**p, color=color, lw=2.62, alpha=0.8)
    ax.plot([0.0], [limit], marker=marker, ms=12, mfc="white", mec=color, mew=4.38, ls="none", clip_on=False)
    return limit, p


def main(argv=None):
    args = parse_args(argv)
    runs = ac.load_runs(args.results)                  # 30 deg runs only
    geometry = next(iter(runs.values()))["geometry"]
    b, alpha = geometry["b_um"], np.radians(geometry["half_angle_deg"])
    D = 1e-3 * args.depth_nm if args.depth_nm else an.small_strain_depth(b)
    D = min((row["D_um"] for row in next(iter(runs.values()))["results"]["fp"]), key=lambda d: abs(d - D))
    _, fp_errors = ac.series(runs, "h_min_um", ac.BAND, "fp", D, "F_error_rel")
    D_eq = D * (1 + fp_errors[-1])                     # from the finest band run
    hb_ab, hb_ratio = handbook(D, b, alpha)
    eq_ab, eq_ratio = handbook(D_eq, b, alpha)

    apply_style(use_tex=True)
    scale_fonts(FONT_SCALE)

    plt.rcParams["lines.linewidth"] = 2.1  # 1.75x the style default; lines print at ~0.25-0.35 scale
    c = get_colors(4)
    fig, (ax_a, ax_r) = plt.subplots(1, 2, figsize=(17, 7))
    limits = {"a": [], "r": []}
    for label, study, ci, marker in FAMILIES:
        h, edge = ac.series(runs, "h_min_um", study, "fec", D, "contact_edge_um")
        _, sd = ac.series(runs, "h_min_um", study, "fec", D, "contact_edge_sd_um")
        h_nm, edge, sd = finest(h, edge, sd)
        ax_a.errorbar(h_nm, 1e3 * (edge - b), yerr=1e3 * sd, color=c[ci], marker=marker, ms=11, ls="none",
                      capsize=6, lw=3.5, label=label)
        if len(h_nm) >= 3:
            limits["a"].append(f"{short(label)}: {with_limit(ax_a, h_nm, 1e3 * (edge - b), c[ci], marker)[0]:.2f} nm")
        h, F_fp = ac.series(runs, "h_min_um", study, "fp", D, "F_fem_uN")
        _, F_fec = ac.series(runs, "h_min_um", study, "fec", D, "F_fem_uN")
        h_nm, ratio = finest(h, 100 * (F_fec / F_fp - 1))
        ax_r.plot(h_nm, ratio, color=c[ci], marker=marker, ms=11, ls="none")
        if len(h_nm) >= 3:
            limits["r"].append(rf"{short(label)}: {with_limit(ax_r, h_nm, ratio, c[ci], marker)[0]:.4f}\,\%")

    for ax, hb, eq in ((ax_a, hb_ab, eq_ab), (ax_r, hb_ratio, eq_ratio)):
        ax.axhline(hb, color=c[3], ls="--", lw=4.38)
        ax.axhline(eq, color="k", ls=":", lw=4.38)
        ax.set_xlim(-0.15, H_MAX_NM + 0.3)
        ax.set_xlabel(r"$h_{\min}$ (nm)")
        ax.grid(True, alpha=0.3)
    ax_a.set_ylabel(r"contact edge $a - b$ (nm)")
    ax_r.set_ylabel(r"$F_{\rm FEC}/F_{\rm FP} - 1$ (\%)")
    ax_a.set_ylim(hb_ab - 1.5, eq_ab + 0.95)                            # room for the note above the lines
    ax_r.set_ylim(top=max(ax_r.get_ylim()[1], eq_ratio + 0.0009))     # room for the panel letter
    for ax, letter, key, x, y, ha in ((ax_a, "a", "a", 0.04, 0.97, "left"), (ax_r, "b", "r", 0.04, 0.37, "left")):
        ax.text(0.97, 0.97, f"({letter})", transform=ax.transAxes, ha="right", va="top", fontsize=FONT_LABEL)
        if limits[key]:
            ax.text(x, y, "limits at $h_{\\min} = 0$:\n" + "\n".join(limits[key]), transform=ax.transAxes,
                    ha=ha, va="top", fontsize=FONT_SMALL, linespacing=1.3)

    handles, labels = ax_a.get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=c[3], ls="--", lw=4.38), plt.Line2D([], [], color="k", ls=":", lw=4.38),
                plt.Line2D([], [], color="0.3", lw=2.62, marker="o", mfc="white", mec="0.3", ms=10)]
    labels += [r"analytical model at equal depth",
               r"analytical model at equal load (its FP carries the FEM's load)",
               r"power law through the finest three, to its limit at $h_{\min} = 0$"]
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=FONT_LEGEND, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(rf"Frustum at {200 * D / (np.pi * b):.0f}\% strain, $L = {ac.BAND['L_factor']:g}\,b$: "
                 r"bars are the spread (sd) over the rays",
                 fontsize=FONT_LEGEND)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir) / f"convergence_{1e3 * D:g}nm".replace(".", "p")    # 842.5 -> 842p5
    save_figure(fig, str(out), formats=["png", "pdf"], dpi=250)
    print(f"  {out}.pdf / .png")


if __name__ == "__main__":
    main()
