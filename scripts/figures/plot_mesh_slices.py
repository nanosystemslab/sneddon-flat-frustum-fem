"""
Slices of the frustum_contact.py meshes: the y = 0 symmetry face (the x-z
plane through the punch axis) of the mesh-refinement and flank-band series.

  mesh_slices_edge   close-ups at the punch edge, no band vs the 12 nm band, h_min = 4, 2, 1 nm
  mesh_slices_zoom   the 1 nm band mesh from the whole substrate down to the edge

Each mesh is rebuilt with frustum_contact.build_mesh (L = 100 b, growth 0.3,
as on Koa) and its face cached in <out-dir>/mesh_slices/<name>.npz; the 1 nm
band mesh (3.7 M cells) takes about 8 min the first time.

Run from the repo root:
    python scripts/figures/plot_mesh_slices.py [--out-dir figures_contact] [--rebuild]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402
import frustum_contact as fc  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors, FONT_LABEL  # noqa: E402

FONT_SMALL = round(0.82 * FONT_LABEL)
L_FACTOR, GROWTH = 100, 0.3
MESHES = [  # name, h_min (nm), band (nm)
    ("mesh_h4", 4, 0), ("mesh_h2", 2, 0), ("mesh_h1", 1, 0),
    ("band12_h4", 4, 12), ("band12_h2", 2, 12), ("band12_h1", 1, 12),
]
D_LIMIT = np.floor(1e4 * an.small_strain_depth(fc.B_FLAT)) / 1e4        # 842.5 nm, the runs' last depth
A_MINUS_B_NM = 1e3 * (an.radius_from_depth(D_LIMIT, fc.B_FLAT, fc.ALPHA) - fc.B_FLAT)
EDGE_X_NM, EDGE_Z_NM = (-25.0, 45.0), (-35.0, 0.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--rebuild", action="store_true", help="rebuild the meshes even if their faces are cached")
    return p.parse_args(argv)


def symmetry_face(h_nm, band_nm):
    """Polygons (n, corners, 2) of the y = 0 face in (x, z), um, and the mesh's cell count."""
    from dolfinx.mesh import entities_to_geometry
    from mpi4py import MPI
    domain, _, facet_tags = fc.build_mesh(L_FACTOR, 1e-3 * h_nm, GROWTH, MPI.COMM_WORLD, band=1e-3 * band_nm)
    nodes = entities_to_geometry(domain, 2, facet_tags.find(fc.SYM_Y_TAG))
    corners = nodes[:, :3] if domain.topology.cell_name() == "tetrahedron" else nodes[:, [0, 1, 3, 2]]
    xyz = domain.geometry.x[corners]
    assert np.allclose(xyz[:, :, 1], 0.0, atol=1e-9), "symmetry face is not y = 0"
    return xyz[:, :, [0, 2]], domain.topology.index_map(3).size_global


def load_faces(cache_dir, rebuild):
    cache_dir.mkdir(parents=True, exist_ok=True)
    faces = {}
    for name, h_nm, band_nm in MESHES:
        path = cache_dir / f"{name}.npz"
        if rebuild or not path.exists():
            poly, cells = symmetry_face(h_nm, band_nm)
            np.savez(path, tri_xz_um=poly, cells=cells, h_min_nm=h_nm, band_nm=band_nm)
            print(f"  built {name}: {cells} cells", flush=True)
        z = np.load(path)
        faces[name] = (z["tri_xz_um"], int(z["cells"]), float(z["h_min_nm"]), float(z["band_nm"]))
    return faces


def draw(ax, poly, x_lim, z_lim, lw, edgecolor="0.2"):
    """Edges of the elements that reach into the window, at true aspect ratio."""
    lo, hi = poly.min(axis=1), poly.max(axis=1)
    keep = (hi[:, 0] >= x_lim[0]) & (lo[:, 0] <= x_lim[1]) & (hi[:, 1] >= z_lim[0]) & (lo[:, 1] <= z_lim[1])
    ax.add_collection(PolyCollection(poly[keep], facecolors="none", edgecolors=edgecolor, linewidths=lw))
    ax.set_xlim(*x_lim)
    ax.set_ylim(*z_lim)
    ax.set_aspect("equal")


def mark_edges(ax, band_nm, colors, label):
    """rho = b, the frustum's contact edge at the small-strain limit, and the flank band."""
    ax.axvline(0.0, color="k", ls=":", lw=2)
    ax.axvline(A_MINUS_B_NM, color=colors[3], ls="--", lw=2.5)
    top = ax.get_xaxis_transform()
    if band_nm > 0:
        ax.plot([0.0, band_nm], [1.03, 1.03], color=colors[1], lw=6, transform=top, clip_on=False,
                solid_capstyle="butt")
        ax.text(band_nm + 1.0, 1.03, "strip", transform=top, ha="left", va="center", fontsize=FONT_SMALL)
    if label:
        ax.text(-0.6, -33.5, r"$\rho = b$", ha="right", va="bottom", fontsize=FONT_SMALL)
        ax.text(A_MINUS_B_NM + 0.6, -33.5, rf"$a$ at {1e3 * D_LIMIT:.1f} nm", ha="left", va="bottom",
                fontsize=FONT_SMALL)


def edge_closeups(faces, colors):
    fig, axes = plt.subplots(2, 3, figsize=(21, 9.6), sharex=True, sharey=True)
    for row, prefix in enumerate(("mesh", "band12")):
        for col, h in enumerate((4, 2, 1)):
            ax = axes[row, col]
            poly, cells, h_min, band_nm = faces[f"{prefix}_h{h}"]
            nm = np.stack([1e3 * (poly[..., 0] - fc.B_FLAT), 1e3 * poly[..., 1]], axis=-1)
            draw(ax, nm, EDGE_X_NM, EDGE_Z_NM, lw=0.6)
            mark_edges(ax, band_nm, colors, label=(row, col) == (0, 0))
            at_edge = h_min + GROWTH * max(A_MINUS_B_NM - band_nm, 0.0)
            ax.set_title(rf"$h_{{\min}} = {h_min:g}$ nm, {cells / 1e6:.2f} M cells" "\n"
                         rf"elements at $a$: {at_edge:.1f} nm", fontsize=FONT_SMALL, pad=18 if band_nm else 8)
            if row == 1:
                ax.set_xlabel(r"$\rho - b$ (nm)")
            if col == 0:
                ax.set_ylabel(("no strip" if band_nm == 0 else f"{band_nm:g} nm strip of fine elements") + "\n" + r"$z$ (nm)")
    fig.tight_layout()
    return fig


def zoom_sequence(faces, colors, name="band12_h1"):
    """Square windows from the whole substrate down to the punch edge."""
    poly, cells, h_min, band_nm = faces[name]
    b, L = fc.B_FLAT, L_FACTOR * fc.B_FLAT
    sizes_um = [L, 100.0, 10.0, 1.0, 0.1, 0.025]
    titles = [rf"whole substrate, {L:.0f} $\mu$m", r"100 $\mu$m", r"10 $\mu$m", r"1 $\mu$m", "100 nm", "25 nm"]
    fig, axes = plt.subplots(2, 3, figsize=(19, 13.5))
    for i, (ax, S, title) in enumerate(zip(axes.flat, sizes_um, titles)):
        x0 = max(0.0, b - 0.5 * S)
        small = S < 0.5
        scale, shift = (1e3, b) if small else (1.0, 0.0)          # nm about b, or um
        xy = np.stack([scale * (poly[..., 0] - shift), scale * poly[..., 1]], axis=-1)
        draw(ax, xy, (scale * (x0 - shift), scale * (x0 + S - shift)), (-scale * S, 0.0), lw=0.5)
        ax.axvline(scale * (b - shift), color="k", ls=":", lw=2)
        if small:
            ax.axvline(A_MINUS_B_NM, color=colors[3], ls="--", lw=2.5)
        if i + 1 < len(sizes_um):
            S1 = sizes_um[i + 1]
            x1 = max(0.0, b - 0.5 * S1)
            ax.add_patch(Rectangle((scale * (x1 - shift), -scale * S1), scale * S1, scale * S1,
                                   fill=False, ec=colors[0], lw=2.5))
        ax.set_title(title, fontsize=FONT_SMALL)
        ax.set_xlabel(r"$\rho - b$ (nm)" if small else r"$\rho$ ($\mu$m)", fontsize=FONT_SMALL)
        ax.set_ylabel(r"$z$ (nm)" if small else r"$z$ ($\mu$m)", fontsize=FONT_SMALL)
        ax.tick_params(labelsize=0.8 * FONT_SMALL)
    fig.suptitle(rf"{band_nm:g} nm strip of fine elements, $h_{{\min}} = {h_min:g}$ nm ({cells / 1e6:.2f} M cells): "
                 rf"each blue box is the next window; dotted $\rho = b$, dashed $a$ at {1e3 * D_LIMIT:.1f} nm",
                 fontsize=FONT_SMALL)
    fig.tight_layout()
    return fig


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir)
    faces = load_faces(out / "mesh_slices", args.rebuild)
    apply_style(use_tex=True)
    colors = get_colors(4)
    for name, fig in (("mesh_slices_edge", edge_closeups(faces, colors)),
                      ("mesh_slices_zoom", zoom_sequence(faces, colors))):
        save_figure(fig, str(out / name), formats=["png", "pdf"], dpi=250)
        print(f"  {out / name}.pdf / .png")


if __name__ == "__main__":
    main()
