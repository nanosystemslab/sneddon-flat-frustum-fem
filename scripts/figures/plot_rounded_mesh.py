"""
The meshes of the rounded-edge runs at the punch edge: the y = 0 symmetry face of the
substrate, with the rounded FEC and FP drawn at first contact above it (true scale), the
arc's ends r1 and r2, the sharp corner b, and the MDR contact radius at 1 % and 5 % mean
strain. Each mesh is rebuilt as imperfect_contact.py builds it (L = 100 b, growth 0.3,
24 nm strip beyond b and r_e inside it) and its face cached in <out-dir>/mesh_slices/.

Run from the repo root:
    python scripts/figures/plot_rounded_mesh.py [--out-dir figures_contact] [--rebuild]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402
import frustum_contact as fc  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors, FONT_LABEL  # noqa: E402

FONT_SMALL = round(0.8 * FONT_LABEL)
L_FACTOR, GROWTH, BAND_NM = 100, 0.3, 24.0
B = fc.B_FLAT
DEPTHS = (0.1685, 0.8425)
PANELS = [  # run name, edge radius (nm), h_min (nm), window rho - b (nm), z (nm)
    ("round_r100_h16", 100, 16, (-160.0, 60.0), (-120.0, 70.0)),
    ("round_r100_h4", 100, 4, (-160.0, 60.0), (-120.0, 70.0)),
    ("round_r500_h16", 500, 16, (-560.0, 100.0), (-380.0, 190.0)),
]


def symmetry_face(h_nm, rounding_nm):
    from dolfinx.mesh import entities_to_geometry
    from mpi4py import MPI
    domain, _, facet_tags = fc.build_mesh(L_FACTOR, 1e-3 * h_nm, GROWTH, MPI.COMM_WORLD,
                                          band=1e-3 * BAND_NM, band_inner=1e-3 * rounding_nm)
    nodes = entities_to_geometry(domain, 2, facet_tags.find(fc.SYM_Y_TAG))
    xyz = domain.geometry.x[nodes[:, :3]]
    assert np.allclose(xyz[:, :, 1], 0.0, atol=1e-9), "symmetry face is not y = 0"
    return xyz[:, :, [0, 2]], domain.topology.index_map(3).size_global


def load_face(cache_dir, name, h_nm, rounding_nm, rebuild):
    path = cache_dir / f"{name}.npz"
    if rebuild or not path.exists():
        poly, cells = symmetry_face(h_nm, rounding_nm)
        np.savez(path, tri_xz_um=poly, cells=cells)
        print(f"  built {name}: {cells} cells", flush=True)
    z = np.load(path)
    return z["tri_xz_um"], int(z["cells"])


def panel(ax, poly, cells, rounding_nm, h_nm, x_lim, z_lim, colors):
    nm = np.stack([1e3 * (poly[..., 0] - B), 1e3 * poly[..., 1]], axis=-1)
    lo, hi = nm.min(axis=1), nm.max(axis=1)
    keep = (hi[:, 0] >= x_lim[0]) & (lo[:, 0] <= x_lim[1]) & (hi[:, 1] >= z_lim[0]) & (lo[:, 1] <= z_lim[1])
    ax.add_collection(PolyCollection(nm[keep], facecolors="none", edgecolors="0.35", linewidths=0.5))
    rho = 1e-3 * rounding_nm
    x = np.linspace(x_lim[0], x_lim[1], 800)
    for alpha, color, name in ((fc.ALPHA, colors[1], "FEC"), (0.0, colors[0], "FP")):
        r1, r2 = an.rounded_arc_limits(B, alpha, rho)
        r = B + 1e-3 * x
        shown = r <= (r2 if alpha == 0.0 else np.inf)
        z = 1e3 * np.array([an.rounded_profile(v, B, alpha, rho) for v in r[shown]])
        ax.plot(x[shown], z, color=color, lw=2.5, label=f"rounded {name} at first contact")
        if alpha == 0.0:
            ax.plot([1e3 * (r2 - B)] * 2, [z[-1], z_lim[1]], color=color, lw=2.5)
        for v, ls in ((r1, ":"), (r2, "--")):
            ax.axvline(1e3 * (v - B), color=color, ls=ls, lw=1.4)
    ax.axvline(0.0, color="k", ls=":", lw=1.4)
    for D, mk in zip(DEPTHS, ("v", "o")):
        a = an.rounded_radius_from_depth(D, B, fc.ALPHA, rho)
        ax.plot(1e3 * (a - B), 0.0, mk, color=colors[1], ms=11, mec="k", zorder=6,
                label=rf"FEC contact edge, $\varepsilon_\mathrm{{m}} = {5 * D / an.small_strain_depth(B):.0f}\%$")
    ax.axvspan(-rounding_nm, BAND_NM, ymin=0.0, ymax=(0.0 - z_lim[0]) / (z_lim[1] - z_lim[0]),
               color=colors[2], alpha=0.07, lw=0)
    ax.set_xlim(*x_lim)
    ax.set_ylim(*z_lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\rho - b$ (nm)")
    ax.set_title(rf"$r_\mathrm{{e}} = {rounding_nm:g}$ nm, $h_\mathrm{{min}} = {h_nm:g}$ nm, "
                 rf"{cells / 1e3:.0f} k cells", fontsize=FONT_SMALL)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out_dir)
    cache = out / "mesh_slices"
    cache.mkdir(parents=True, exist_ok=True)
    faces = {name: load_face(cache, name, h, r_e, args.rebuild) for name, r_e, h, _, _ in PANELS}
    apply_style(use_tex=True)
    colors = get_colors(4)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(22, 7.6))
    for ax, (name, r_e, h, x_lim, z_lim) in zip(axes, PANELS):
        panel(ax, *faces[name], r_e, h, x_lim, z_lim, colors)
    axes[0].set_ylabel(r"$z$ (nm)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=0.85 * FONT_SMALL, frameon=False, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.06))
    fig.text(0.5, 0.005, r"Dotted: arc start $r_1$ (and $\rho = b$, black); dashed: arc end $r_2$. "
             r"Shaded: the strip of fine elements, $b - r_\mathrm{e}$ to $b + 24$ nm. Probe scale, true aspect.",
             ha="center", va="bottom", fontsize=0.8 * FONT_SMALL)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(fig, str(out / "rounded_mesh"), formats=["png", "pdf"], dpi=220)
    print(f"  {out / 'rounded_mesh'}.pdf / .png")


if __name__ == "__main__":
    main()
