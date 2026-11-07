"""
The diamond punches of elastic_punch_contact.py against the rigid punches of
frustum_contact.py on the same substrate mesh, at one depth D of the punch's
top:

  elastic_punch_profiles  surface displacement u_z(rho) under each punch (a),
                          and each diamond punch's shortening c(rho), the rise
                          of its lower surface relative to its top, across the
                          flat edge (b), against its shaft's shortening in
                          uniaxial stress, F H / (pi E b R)
  elastic_punch_with_height  the same, (a) and (b), with the load against punch
                          height on steel as (c), for the paper (--height-table)

In contact the substrate's surface follows the punch's, u_z = -(D - g - c),
so the two panels split D into the substrate's indentation and the punch's
shortening.

Run from the repo root after both sweeps, e.g.
    python scripts/figures/plot_elastic_punch.py results_elastic_punch/band12_h8_g0.3 \\
        results_frustum_contact/band12_h8_g0.3 --out-dir figures_contact
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from plot_contact_figures import FONT_LABEL, WIDE, apply_style, get_colors, save_figure  # noqa: E402
from plot_imperfections import draw_punch_height  # noqa: E402

WHOLE_B = 2.0                     # panel (a): 0 <= rho <= 2 b
EDGE_NM = (-400.0, 120.0)         # panel (b): rho - b (nm)
INK = "0.25"                      # text
MARKERS = 40                      # elastic samples drawn across panel (a)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("elastic_dir", help="elastic_punch_contact.py run")
    p.add_argument("rigid_dir", help="frustum_contact.py run on the same mesh")
    p.add_argument("--depth-nm", type=float, default=None, help="depth of the punch's top (default: the deepest)")
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--no-tex", action="store_true", help="render text without LaTeX")
    p.add_argument("--height-table", default=None,
                   help="punch_height_compliance.txt: also draw the paper's figure, with the load against punch height as (c)")
    return p.parse_args(argv)


def styles():
    """Diamond punches as markers, the rigid ones as lines, in the colors of plot_contact_figures."""
    c = get_colors(4)
    return {"fp": {"elastic": dict(ls="none", marker="*", ms=13, color=c[0], label="FP, diamond"),
                   "rigid": dict(ls="-", lw=5.25, color=c[2], label="FP, rigid"),
                   "shaft": dict(ls=":", lw=4.38, color=c[0])},
            "fec": {"elastic": dict(ls="none", marker="s", ms=8, color=c[1], label="FEC, diamond"),
                    "rigid": dict(ls="--", lw=5.25, color=c[3], label="FEC, rigid"),
                    "shaft": dict(ls=":", lw=4.38, color=c[1])}}


def draw_profiles(ax, ax_edge, el_dir, rg_dir, D, letters="ab"):
    """The surface under each punch, (a), and each diamond punch's shortening across the edge, (b)."""
    el_dir, rg_dir = Path(el_dir), Path(rg_dir)
    el = json.loads((el_dir / "simulation_parameters.json").read_text())
    b = el["geometry"]["b_um"]
    st = styles()
    for punch in ("fp", "fec"):
        row = next(r for r in el["results"][punch] if abs(r["D_um"] - D) < 1e-9)
        pe = np.load(el_dir / f"profile_{punch}_D{1e3 * D:g}nm.npz")
        pr = np.load(rg_dir / f"profile_{punch}_D{1e3 * D:g}nm.npz")

        # (a) The surface under each punch; the elastic samples thinned to about MARKERS across the panel
        whole = pr["r_um"] <= WHOLE_B * b
        ax.plot(pr["r_um"][whole], -1e3 * pr["w_um"][whole], **st[punch]["rigid"])
        r, w = pe["r_um"], pe["w_um"]
        grid = np.linspace(0.0, WHOLE_B * b, MARKERS + 1)
        pick = np.unique(np.abs(r[None, :] - grid[:, None]).argmin(axis=1))
        ax.plot(r[pick], -1e3 * w[pick], **st[punch]["elastic"])

        # (b) The punch's shortening at the ring nodes (linear between them, as the substrate sees it)
        x = 1e3 * (pe["rho_ring_um"] - b)
        keep = (x >= EDGE_NM[0] - 200.0) & (x <= EDGE_NM[1] + 30.0)
        ax_edge.plot(x[keep], 1e3 * pe["rise_um"][keep], lw=2.62, **{**st[punch]["elastic"], "ls": "-"})
        ax_edge.axhline(1e3 * row["shaft_uniaxial_um"], **st[punch]["shaft"])
        ax_edge.text(EDGE_NM[0] + 10.0, 1e3 * row["shaft_uniaxial_um"] + 2.0, f"{punch.upper()} shaft, uniaxial",
                     color=INK, fontsize=0.7 * FONT_LABEL, va="bottom")
        if punch == "fec":
            edge = 1e3 * (row["contact_edge_um"] - b)
            ax_edge.axvline(edge, color=st[punch]["elastic"]["color"], ls="--", lw=2.62, alpha=0.8)
            ax_edge.text(edge - 4.0, 0.5 * (1e3 * row["shortening_edge_um"] + 1e3 * row["shaft_uniaxial_um"]),
                         f"FEC contact edge, {edge:.1f} nm", ha="right", va="center", fontsize=0.7 * FONT_LABEL,
                         color=INK)

    ax.axvline(b, color="k", ls=":", alpha=0.5)
    ax.set_xlim(0.0, WHOLE_B * b)
    ax.set_xlabel(r"Radial distance $\rho$ ($\mu$m)")
    ax.set_ylabel(r"Surface displacement $u_z$ (nm)")
    ax.legend(loc="lower right", title=f"Top displacement {1e3 * D:g} nm")
    ax.text(0.02, 0.97, f"({letters[0]})", transform=ax.transAxes, va="top", fontsize=FONT_LABEL)
    ax.grid(True, alpha=0.3)

    ax_edge.axvline(0.0, color="k", ls=":", alpha=0.5)
    ax_edge.text(0.0, 0.42, r"$\rho = b$ ", transform=ax_edge.get_xaxis_transform(), ha="right", va="center",
                 fontsize=0.7 * FONT_LABEL, color=INK)
    ax_edge.set_xlim(*EDGE_NM)
    ax_edge.set_xlabel(r"$\rho - b$ (nm)")
    ax_edge.set_ylabel(r"Punch shortening $c$ (nm)")
    ax_edge.text(0.02, 0.97, f"({letters[1]})", transform=ax_edge.transAxes, va="top", fontsize=FONT_LABEL)
    ax_edge.grid(True, alpha=0.3)
    return el


def plot_profiles(el_dir, rg_dir, D):
    fig, (ax, ax_edge) = plt.subplots(1, 2, **WIDE)
    draw_profiles(ax, ax_edge, el_dir, rg_dir, D)
    fig.tight_layout()
    return fig


def plot_with_height(el_dir, rg_dir, D, height_table):
    """
    The profiles, (a) and (b), and the load against punch height on steel, (c), in one
    figure for the paper: the journal counts figures, not panels.
    """
    fig = plt.figure(figsize=(WIDE["figsize"][0], 2 * WIDE["figsize"][1]))
    grid = fig.add_gridspec(2, 10)
    ax, ax_edge = fig.add_subplot(grid[0, :6]), fig.add_subplot(grid[0, 6:])
    ax_height = fig.add_subplot(grid[1, 2:8])
    draw_profiles(ax, ax_edge, el_dir, rg_dir, D, letters="ab")
    draw_punch_height(ax_height, height_table, letter="c")
    fig.tight_layout()
    return fig


def main(argv=None):
    args = parse_args(argv)
    el_dir, rg_dir = Path(args.elastic_dir), Path(args.rigid_dir)
    el = json.loads((el_dir / "simulation_parameters.json").read_text())
    D = 1e-3 * args.depth_nm if args.depth_nm is not None else max(r["D_um"] for r in el["results"]["fp"])
    apply_style(use_tex=not args.no_tex)
    plt.rcParams["lines.linewidth"] = 2.1  # 1.75x the style default; lines print at ~0.25-0.35 scale
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    h = f"h{1e3 * el['mesh']['h_min_um']:g}".replace(".", "p")   # save_figure reads a dot as an extension
    figures = {f"elastic_punch_profiles_{h}": plot_profiles(el_dir, rg_dir, D)}
    if args.height_table:
        figures[f"elastic_punch_with_height_{h}"] = plot_with_height(el_dir, rg_dir, D, args.height_table)
    for name, fig in figures.items():
        save_figure(fig, str(out / name), formats=["pdf", "png"])
        print(f"Saved {out / name}.pdf and .png (D = {1e3 * D:g} nm)")


if __name__ == "__main__":
    main()
