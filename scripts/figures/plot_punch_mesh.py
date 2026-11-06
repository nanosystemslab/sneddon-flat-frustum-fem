"""
Slices of the elastic_punch_contact.py punch meshes: the y = 0 symmetry face
of the cylinder (FP) and the frustum (FEC) at h_min = 4 nm with the 12 nm
flank band, drawn on the band12_h4 substrate face of plot_mesh_slices.py.

  mesh_slices_punch   each punch on the substrate, whole and at the punch edge

Each punch mesh is rebuilt with elastic_punch_contact.build_punch_mesh (2b
tall, elements at most 0.05 b) and its face cached in
<out-dir>/mesh_slices/punch_<fp|fec>_band12_h4.npz; the substrate face is
plot_mesh_slices.py's cache there, built here if it is missing.

Run from the repo root:
    python scripts/figures/plot_punch_mesh.py [--out-dir figures_contact] [--rebuild]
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
import elastic_punch_contact as ep  # noqa: E402
import frustum_contact as fc  # noqa: E402
import plot_mesh_slices as pms  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors  # noqa: E402

H_NM, BAND_NM = 4, 12                           # the band12_h4 substrate's
WHOLE_RHO, WHOLE_Z = (0.0, 2.6), (-0.9, 2.05)   # windows of the whole punch, / b
EDGE_Z_NM = (-35.0, 45.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-dir", default=str(REPO / "figures_contact"))
    p.add_argument("--rebuild", action="store_true", help="rebuild the punch meshes even if their faces are cached")
    return p.parse_args(argv)


def punch_face(punch):
    """Polygons (n, 3, 2) of the punch's y = 0 face in (x, z), um, and the mesh's cell count."""
    from dolfinx.mesh import entities_to_geometry
    from mpi4py import MPI
    domain, _, facet_tags = ep.build_punch_mesh(punch, ep.H_FACTOR, 1e-3 * H_NM, pms.GROWTH, MPI.COMM_WORLD,
                                                band=1e-3 * BAND_NM)
    nodes = entities_to_geometry(domain, 2, facet_tags.find(ep.PUNCH_SYM_Y_TAG))
    xyz = domain.geometry.x[nodes[:, :3]]
    assert np.allclose(xyz[:, :, 1], 0.0, atol=1e-9), "symmetry face is not y = 0"
    return xyz[:, :, [0, 2]], domain.topology.index_map(3).size_global


def load_faces(cache_dir, rebuild):
    """The substrate's face and each punch's, (polygons, cells), from the cache or rebuilt."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"band{BAND_NM}_h{H_NM}"
    path = cache_dir / f"{name}.npz"
    if not path.exists():                       # in plot_mesh_slices.py's format
        poly, cells = pms.symmetry_face(H_NM, BAND_NM)
        np.savez(path, tri_xz_um=poly, cells=cells, h_min_nm=H_NM, band_nm=BAND_NM)
        print(f"  built {name}: {cells} cells", flush=True)
    z = np.load(path)
    substrate = (z["tri_xz_um"], int(z["cells"]))
    punches = {}
    for punch in ("fp", "fec"):
        path = cache_dir / f"punch_{punch}_{name}.npz"
        if rebuild or not path.exists():
            poly, cells = punch_face(punch)
            np.savez(path, tri_xz_um=poly, cells=cells, h_min_nm=H_NM, band_nm=BAND_NM)
            print(f"  built punch_{punch}_{name}: {cells} cells", flush=True)
        z = np.load(path)
        punches[punch] = (z["tri_xz_um"], int(z["cells"]))
    return substrate, punches


def punch_slices(substrate, punches, colors):
    b = fc.B_FLAT
    sub_poly, sub_cells = substrate
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 14))
    for row, (punch, (poly, cells)) in enumerate(punches.items()):
        ax = axes[row, 0]
        for p, color in ((sub_poly, "0.55"), (poly, colors[0])):
            pms.draw(ax, p, (b * WHOLE_RHO[0], b * WHOLE_RHO[1]), (b * WHOLE_Z[0], b * WHOLE_Z[1]), lw=0.25,
                     edgecolor=color)
        name = "cylinder (FP)" if punch == "fp" else "frustum (FEC)"
        ax.set_title(rf"{name}: {cells / 1e3:.0f} k cells; substrate {sub_cells / 1e3:.0f} k",
                     fontsize=pms.FONT_SMALL)
        ax.set_xlabel(r"$\rho$ ($\mu$m)")
        ax.set_ylabel(r"$z$ ($\mu$m)")
        ax = axes[row, 1]
        for p, color in ((sub_poly, "0.45"), (poly, colors[0])):
            nm = np.stack([1e3 * (p[..., 0] - b), 1e3 * p[..., 1]], axis=-1)
            pms.draw(ax, nm, pms.EDGE_X_NM, EDGE_Z_NM, lw=0.6, edgecolor=color)
        pms.mark_edges(ax, BAND_NM, colors, label=True)
        ax.set_title(r"at the punch edge (dashed: the rigid frustum's $a$)", fontsize=pms.FONT_SMALL, pad=30)
        ax.set_xlabel(r"$\rho - b$ (nm)")
        ax.set_ylabel(r"$z$ (nm)")
    fig.suptitle(rf"Diamond punch (blue) on the substrate (gray), $y = 0$ faces: $h_{{\min}} = {H_NM}$ nm, "
                 rf"{BAND_NM} nm flank band", fontsize=pms.FONT_SMALL)
    fig.tight_layout()
    return fig


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir)
    substrate, punches = load_faces(out / "mesh_slices", args.rebuild)
    apply_style(use_tex=True)
    fig = punch_slices(substrate, punches, get_colors(4))
    save_figure(fig, str(out / "mesh_slices_punch"), formats=["png", "pdf"], dpi=250)
    print(f"  {out / 'mesh_slices_punch'}.pdf / .png")


if __name__ == "__main__":
    main()
