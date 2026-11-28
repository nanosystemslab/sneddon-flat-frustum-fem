# sneddon-flat-frustum-fem

Analytical solutions and FEniCSx / DOLFINx finite-element models for the
indentation of an elastic half-space by a **flat-end conical (FEC) punch**,
or truncated cone, and by the **flat-end cylindrical punch (FP)** of the
same face radius. The code backs the paper

> E. J. Rocheville and J. J. Brown, *Analytical Criterion and Finite Element Verification of a Flat-End
> Conical and Flat-End Cylindrical Punch Assumption with Edge
> Rounding, Tilt, and Punch Compliance* (revision under review,
> Journal of Materials Research).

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

The code of the submitted version (v0.2.4: bonded FEM, Sneddon derivation)
is kept as the legacy files listed at the end.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20129441.svg)](https://doi.org/10.5281/zenodo.20129441)

The badge is the **concept DOI**, which always resolves to the latest
archived release.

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
│   ├── coupling_check.py       # coarse checks of the coupling (stiff punch = rigid, force balance)
│   ├── manuscript_numbers.py   # checks that FEM numbers quoted in the manuscript match the results
│   ├── mesh_quality.py         # edge aspect ratios of the series meshes
│   └── radial_displacement.py  # the substrate's radial surface displacement at the edge
├── tests/                      # pytest suite (FEM tests use small meshes)
├── hpc/koa/                    # container recipe, SLURM scripts and the manifests of every production run
└── (legacy v0.2.4 files, below)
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
(`--contact-quad-degree`). The elastic punch and the rigid run it is compared with were
run locally:

```bash
mkdir -p figures_contact
python elastic_punch_contact.py --hmin-nm 4 --growth 0.3 --band-nm 12 --out-dir results_elastic_punch/band12_h4_g0.3
python frustum_contact.py --L-factor 100 --hmin-nm 4 --growth 0.3 --band-nm 12 --out-dir results_frustum_contact/band12_h4_g0.3
python scripts/elastic_vs_rigid.py results_elastic_punch/band12_h4_g0.3 results_frustum_contact/band12_h4_g0.3 \
    | tee figures_contact/elastic_vs_rigid_h4.txt
python punch_height_compliance.py         # before plot_imperfections.py, which reads its table
```

Then, from the repo root (outputs in `figures_contact/`):

| Paper item | Command |
|---|---|
| ξ map | `python scripts/figures/plot_xi_map.py` |
| FEM against the handbook | `python plot_contact_figures.py results_koa/<finest run>` |
| Convergence | `python scripts/figures/plot_convergence.py results_koa` |
| Error budget | `python analyze_convergence.py results_koa` |
| Elastic punch | `python scripts/figures/plot_elastic_punch.py <elastic run> <rigid run>` |
| Rounded edge, tilt, punch height | `python scripts/figures/plot_imperfections.py` |
| Rounding and tilt tables | `python scripts/imperfection_results.py` |
| Analytical statements | `python scripts/imperfection_tables.py \| tee figures_contact/imperfection_analytic.txt` |
| Mesh slices (supplement) | `python scripts/figures/plot_mesh_slices.py` |
| Punch and rounded-edge meshes | `python scripts/figures/plot_punch_mesh.py`, `python scripts/figures/plot_rounded_mesh.py` |
| Mesh quality | `python scripts/mesh_quality.py` |

The polycarbonate indentation comparison in the paper uses the FEM's tilted
flat-punch curve from `results_imperfect/`; the code that reads the
instrument data is not part of this repository.

Result folders and `figures_contact/` are git-ignored and are regenerated by
the commands above.

## Legacy files (v0.2.4, the submitted version)

`sneddon_analytical.py`, `flat_punch.py`, `frustum.py`, `compare_punches.py`,
`plot_contact_stress_log.py`, `fp_fec_stress_table.py`,
`sneddon_comparison.py`, `cone_contact_analysis.py` and
`scripts/figures/{figure1_mesh,plot_displacement_crosssection,plot_von_mises_crosssection,make_scalebars}.py`
produced the submitted results: a 3-D FEM with the punch bonded to the
substrate, and the Sneddon (1965) analytical comparison. Nothing in the
revision imports them. `pyvista` is needed only for the cross-section
figures. To reproduce the submitted figures, check out tag `v0.2.4`.

## License

MIT, see [LICENSE](LICENSE).

## Citing this code

Please cite the archived Zenodo release; `CITATION.cff` is read by GitHub's
"Cite this repository".

```text
Rocheville, E. J. (2026). sneddon-flat-frustum-fem [Computer software].
Zenodo. https://doi.org/10.5281/zenodo.20129441
```

To pin one archived snapshot, use that release's version DOI.

## Author

Ethan Jon Rocheville, University of Hawaiʻi at Mānoa, Nanosystems Lab.
ORCID: [0009-0004-6667-737X](https://orcid.org/0009-0004-6667-737X)
