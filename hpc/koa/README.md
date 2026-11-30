# Running the rigid-punch contact FEM on Koa (UH Mānoa HPC)

`frustum_contact.py` runs one configuration (mesh, both rigid punches, the depth
sweep up to the 5 % small-strain limit) with MPI inside an apptainer container
on one node. The convergence studies are SLURM arrays over manifest files, one
configuration per line.

| File | What it is |
|---|---|
| `dolfinx-fe.def` | image recipe: DOLFINx 0.9 + gmsh 4.13.1 + scipy, built once as `~/dolfinx-fe.sif` |
| `sync_to_koa.sh` / `sync_from_koa.sh` | rsync the code up (files listed in `.git/info/exclude` stay local) / `results_koa/`, `results_imperfect/` and the logs down |
| `run_tests.slurm` | the unit tests inside the container, including the 2-rank MPI test |
| `run_frustum_contact.slurm` | array job: one manifest line per task |
| `manifest_mesh.txt` | mesh refinement at L = 100 b |
| `manifest_domain.txt` | domain size L = 25–400 b |
| `manifest_penalty.txt` | penalty kappa0 = 1e2, 1e4 |
| `manifest_quad.txt` | contact quadrature degree 4, 6, 8 at h_min = 8 nm |
| `manifest_edge.txt` | refinement round 2: h2 and h1 rerun with ring-averaged pressures and the measured frustum edge (the h0.5 line was not run) |
| `manifest_band.txt` | flank band: element size from the strip b < r < b + 12 nm, h_min = 4, 2, 1 nm (h1: 40 ranks, 180 GB) |
| `manifest_angle.txt` | the frustum at cone half-angles of 52° and 72° (Table S2d and Table 1) |
| `run_elastic_punch.slurm` | array job for `elastic_punch_contact.py`, results in `results_elastic_punch/<name>/` |
| `manifest_elastic_datasheet.txt` | the elastic punch with the datasheet diamond (1140 GPa, ν = 0.07), on steel and on a 3 GPa substrate |
| `run_imperfect_contact.slurm` | array job for `imperfect_contact.py`: rounded edge and tilt, results in `results_imperfect/<name>/` |
| `manifest_imperfect_small.txt` | rounded edge and tilt on the coarser meshes (10 ranks, 48 GB) |
| `manifest_imperfect.txt` | the same at h_min down to 4 nm (20 ranks, 100 GB) |
| `manifest_imperfect_large.txt` | tilt at h_min = 4 nm and the finer grading (40 ranks, 180 GB) |
| `manifest_imperfect_r25.txt` | the 25 nm edge at h_min = 2 nm: line 0 sizes the mesh (`--mesh-only`, writes `mesh_size.json`), line 1 is the run, resources set from that size |
| `manifest_imperfect_smalleta.txt` | the start of partial contact on a tilted FP, eta = 0.1–1, fine elements 600 nm inside the rim, with its aligned run |
| `manifest_imperfect_edge4.txt` | the frustum's contact edge around the rim with edge search version 2: tilted and aligned at 4 nm, and the aligned 16 nm run, in new `*_edge` folders |

## Each round

From the laptop, after `ssh koa` (DUO) has opened the shared connection:

```bash
bash hpc/koa/sync_to_koa.sh
ssh koa 'cd sneddon-flat-frustum-fem && sbatch hpc/koa/run_tests.slurm'     # must pass first
```

Then on Koa, from `~/sneddon-flat-frustum-fem`, one array per manifest:

```bash
M=hpc/koa/manifest_mesh.txt; N=$(grep -cv -e '^#' -e '^$' $M)
sbatch --array=0-$((N-1)) --export=ALL,MANIFEST=$M hpc/koa/run_frustum_contact.slurm
```

Results: `results_koa/<name>/` (and `results_imperfect/<name>/` for `imperfect_contact.py`) holds `simulation_parameters.json` (every row:
depth, mean strain, FEM and handbook load, force balance, contact radius,
Newton iterations, time; for the frustum, the contact edge measured on 90
rays), `load_depth.csv` and the surface profiles (`profile_<punch>_D<depth>nm.npz`:
pointwise displacement and pressure along one ray, ring-averaged pressure,
FEM next to the handbook). Pull them with
`bash hpc/koa/sync_from_koa.sh` (`FIELDS=1` also pulls the XDMF fields).

## Koa notes

- Home is `noexec` and apptainer is only on compute nodes; everything executes
  inside the image (see `dolfinx-fe.def` for the one-time build).
- The DOLFINx JIT cache goes to node-local `/tmp` per task. A shared cache in
  home corrupted when many tasks compiled at once (2026-10-06).
- Gmsh can build a slightly different mesh from the same arguments on different
  nodes (a few hundred cells in 3.4e5), so compare runs only after checking
  their cell counts; `scripts/imperfection_results.py` marks pairs that differ.
- `--cleanenv` keeps SLURM's variables out of the container, so its `mpirun`
  forks the ranks on the allocated node.
- Node sizes (2026-10-27): mostly 20–24 cores with 128 GB, and 40 cores with
  193 GB on `shared`. `sandbox` (20 cores, 4 h limit) usually has idle nodes,
  which suits the test job.
- Local `mpirun` on the Mac cannot start 2 ranks (the firewall blocks Open MPI's
  PMIx connection), so the parallel path is only tested here.
