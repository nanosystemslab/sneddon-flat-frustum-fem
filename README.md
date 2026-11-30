# sneddon-flat-frustum-fem

Analytical solutions and FEniCSx / DOLFINx finite-element models for the
indentation of an elastic half-space by a **flat-end conical (FEC) punch**,
or truncated cone, and by the **flat-end cylindrical punch (FP)** of the
same face radius. The code backs the paper

> E. J. Rocheville and J. J. Brown, *Evaluating Assumptions of Edge Rounding, Tilt, and Punch Compliance on Flat-End Indentation*
> (revision under review, Journal of Materials Research).

It holds:

- the frustum's closed form (Popov, Heß & Willert 2019, *Handbook of Contact
  Mechanics*, §2.5.9) and the criterion along ξ = D tan α / b for when the
  frustum's load and area stay within a given margin of the flat punch's;
- a rigid-punch, frictionless penalty-contact 3-D FEM of both punches, with
  its convergence studies and error budget;
- the same FEM with a rounded edge, a tilted face, and both together;
- an elastic (diamond) punch coupled to the substrate, and the punch's series
  compliance against its height;
- the no-slip frustum (handbook §2.6) as the other friction limit.

The code of the submitted version (bonded FEM, Sneddon derivation) is at
tag `v0.2.4`.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24674788.svg)](https://doi.org/10.5281/zenodo.24674788)

The badge is the **concept DOI**, which always resolves to the latest
archived release. The paper's version, v0.3.0, is
[10.5281/zenodo.24674789](https://doi.org/10.5281/zenodo.24674789). Releases
v0.2.2–v0.2.4 are archived under the earlier concept DOI
[10.5281/zenodo.20129441](https://doi.org/10.5281/zenodo.20129441).

## Layout

```
sneddon-flat-frustum-fem/
├── frustum_analytical.py       # handbook frustum and flat punch: D(a), F(a), pressure, displacement; xi criterion;
│                               #   rounded edge (MDR), tilted punch, edge strain, error budget helpers
├── no_slip_frustum.py          # the frustum with no slip (handbook Sect. 2.6.1 march)
├── frustum_contact.py          # FEM: rigid FP and FEC, penalty contact, P2 tets, 90-degree sector (or half model)
├── imperfect_contact.py        # FEM: the same with a rounded edge and/or a tilted face (half model for a tilt)
├── elastic_punch_contact.py    # FEM: elastic punch coupled to the substrate (Dirichlet-Neumann, Aitken)
├── punch_height_compliance.py  # the punch's series compliance against its height, without a contact solve
├── analyze_convergence.py      # error budget and convergence of the Koa studies
├── plot_contact_figures.py     # probe-scale figures of one frustum_contact.py run; shared figure style
├── scripts/
│   ├── figures/plot_*.py       # the paper's figures (table below)
│   ├── imperfection_results.py # rounded and tilted FEM runs against the analytical values
│   ├── imperfection_tables.py  # analytical numbers of the rounding, tilt, edge-strain and friction statements
│   ├── imperfect_progress.py   # tilted and composite runs read from their Koa logs
│   ├── elastic_vs_rigid.py     # elastic against rigid punch on the same mesh: loads, reciprocity, compliance split
│   ├── manuscript_numbers.py   # checks that FEM numbers quoted in the manuscript match the results
│   ├── mesh_quality.py         # edge aspect ratios of the series meshes
│   └── radial_displacement.py  # the substrate's radial surface displacement at the edge
├── tests/                      # pytest suite (FEM tests use small meshes)
└── hpc/koa/                    # container recipe, SLURM scripts and the manifests of every production run
```

## Dependencies

The analytical code, figures and tests need `numpy`, `scipy`, `matplotlib`,
`gmsh` 4.13.1 and `pytest` (`requirements.txt`). Every FEM script also needs
DOLFINx 0.9.0 with `ufl`, `basix`, `petsc4py` and `mpi4py`:

```bash
conda create -n fenicsx -c conda-forge fenics-dolfinx=0.9.0 mpich python-gmsh=4.13.1 scipy matplotlib pytest
conda activate fenicsx
```

The production runs used the apptainer image built from
`hpc/koa/dolfinx-fe.def` (same versions). Mesh cell counts depend on the gmsh
version, and gmsh can build a slightly different mesh from the same arguments
on different machines, so scripts that compare two runs check that both are on
the same mesh.

```bash
python -m pytest -q tests                 # the 2-rank MPI test runs on Koa (hpc/koa/run_tests.slurm)
```

### Optional figure style

The figure scripts use a personal styling module, `figure_style.style`, when
the environment variable `FIGURE_STYLE_DIR` names the folder that contains
it; otherwise they fall back to Matplotlib defaults and a small Paul Tol
palette. Text is set with LaTeX, so a TeX installation is needed;
`plot_contact_figures.py`, `plot_elastic_punch.py` and
`plot_imperfections.py` also take `--no-tex`.

## Reproducing the paper

Production runs went through `hpc/koa/` (see its README): each
`manifest_*.txt` line is one run, `<name> <arguments>`, written to
`results_koa/<name>/` (`frustum_contact.py`) or `results_imperfect/<name>/`
(`imperfect_contact.py`). The paper's settings are growth G = 0.3, a 12 nm
flank strip, L = 100 b, κ0 = 1e3, and depths up to 842.5 nm (5 % mean
contact strain). `manifest_quad.txt` checks the contact quadrature degree
(`--contact-quad-degree`) and `manifest_angle.txt` the frustum at 52° and 72°.
The elastic punch with the datasheet diamond (E = 1140 GPa, ν = 0.07) ran from
`manifest_elastic_datasheet.txt` with `run_elastic_punch.slurm`, into
`results_elastic_punch/<name>/`. The rigid runs it is compared with, on the same
meshes, were run locally:

```bash
mkdir -p figures_contact
python frustum_contact.py --L-factor 100 --hmin-nm 4 --growth 0.3 --band-nm 12 --out-dir results_frustum_contact/band12_h4_g0.3
python frustum_contact.py --L-factor 100 --hmin-nm 8 --growth 0.3 --band-nm 12 --out-dir results_frustum_contact/band12_h8_g0.3
python scripts/elastic_vs_rigid.py results_elastic_punch/band12_h4_g0.3_dia1140 results_frustum_contact/band12_h4_g0.3 \
    | tee figures_contact/elastic_vs_rigid_h4_dia1140.txt
python scripts/elastic_vs_rigid.py results_elastic_punch/band12_h8_g0.3_E3GPa_dia1140 results_frustum_contact/band12_h8_g0.3 \
    | tee figures_contact/elastic_vs_rigid_h8_E3GPa_dia1140.txt     # the 3 GPa substrate
python punch_height_compliance.py --out figures_contact/punch_height_compliance.txt   # before Fig. 4, which reads it
```

Then, from the repo root (outputs in `figures_contact/`):

| Paper item | Command |
|---|---|
| Fig. 2, FEM against the analytical model | `python plot_contact_figures.py results_koa/band12_h1_g0.3` |
| Fig. 3, convergence | `python scripts/figures/plot_convergence.py results_koa` |
| Fig. 4, elastic punch and punch height | `python scripts/figures/plot_elastic_punch.py results_elastic_punch/band12_h4_g0.3_dia1140 results_frustum_contact/band12_h4_g0.3 --height-table figures_contact/punch_height_compliance.txt` |
| Figs. 5 and 6, rounded edge and tilt | `python scripts/figures/plot_imperfections.py --which rounding,tilt` |
| Fig. S3, Table 1 (analytical rows), Table S1 | `python scripts/figures/plot_xi_map.py` |
| Fig. S5, mesh | `python scripts/figures/plot_mesh_slices.py` (`mesh_slices_zoom`) |
| Table S2, error budget | `python analyze_convergence.py results_koa` |
| Table S3, elastic punch | the `elastic_vs_rigid.py` outputs above |
| Table S4 and the rounding, tilt, edge-strain and friction numbers | `python scripts/imperfection_results.py`; `python scripts/imperfection_tables.py \| tee figures_contact/imperfection_analytic.txt` |
| Mesh quality (SI) | `python scripts/mesh_quality.py` |
| Radial surface displacement (SI) | `python scripts/radial_displacement.py` |

Fig. 1 and the schematics of Figs. S4 and S6–S8 are drawings, not script
output. The polycarbonate indentation comparison (Fig. 7, Fig. S9) uses the
FEM's tilted flat-punch curve from `results_imperfect/`; the code that reads
the instrument data is not part of this repository.

Result folders and `figures_contact/` are git-ignored and are regenerated by
the commands above.

## Submitted version

The submitted results (a 3-D FEM with the punch bonded to the substrate, and
the Sneddon (1965) analytical comparison) came from code that the revision
replaced. To reproduce them, check out tag `v0.2.4`.

## License

MIT, see [LICENSE](LICENSE).

## Citing this code

Please cite the archived Zenodo release; `CITATION.cff` is read by GitHub's
"Cite this repository".

```text
Rocheville, E. J. (2026). sneddon-flat-frustum-fem [Computer software].
Zenodo. https://doi.org/10.5281/zenodo.24674788
```

To pin one archived snapshot, use that release's version DOI, e.g.
https://doi.org/10.5281/zenodo.24674789 for v0.3.0, the version of the paper.

## Author

Ethan Jon Rocheville, University of Hawaiʻi at Mānoa, Nanosystems Lab.
ORCID: [0009-0004-6667-737X](https://orcid.org/0009-0004-6667-737X)
