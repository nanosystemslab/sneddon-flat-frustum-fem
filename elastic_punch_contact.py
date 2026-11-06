"""
Elastic (diamond) frustum (flat-ended cone, FEC) and cylindrical flat punch
(FP) pressed into the elastic substrate of frustum_contact.py, with the same
frictionless, non-bonded penalty contact, on a 90-degree sector of quadratic
tetrahedra at the nanoindenter probe scale.

Same structure as frustum_contact.py:
    mesh -> governing equations -> boundary conditions -> solver -> post-processing

Changes from frustum_contact.py (JMR revision, Reviewer 3 item 2):
  - The punch is meshed and elastic (diamond, E = 1200 GPa, nu = 0.2, as in
    the submitted model), 2b tall, its top pushed down uniformly as if by a
    rigid shaft. It is solved in the shaft's frame, u_z = 0 on its top, so
    its lower surface rises by the punch's own shortening c.
  - Contact is the substrate's penalty condition of frustum_contact.py, with
    the punch surface lowered by the top displacement and raised by c. The
    gap is measured vertically in the reference configuration and tangential
    displacements are neglected, as in the half-space theory and the rigid runs.
  - The two bodies exchange ring averages (the hat functions of ring_nodes):
    the substrate's contact force on each ring loads the punch, and the
    punch's shortening averaged over each ring shapes the substrate's
    obstacle. The two transfers are work conjugate, sum_k F_k c_k = sum_i f_i u_i.
  - The two solves alternate until they agree (solve_coupled): the substrate
    as the rigid-punch problem with the punch surface raised by the current
    shortening, then the punch under the substrate's contact forces, each
    update of the shortening relaxed by Aitken's factor (Kuttler & Wall 2008).
  - The depth sweep reports the top displacement split into the substrate's
    indentation and the punch's shortening, for Reviewer 3 item 2.

Units: um, uN, MPa.

Run (local or Koa, serial or MPI):
    python elastic_punch_contact.py --hmin-nm 8 --growth 0.3 --band-nm 12 --out-dir results_elastic_punch/band12_h8
"""

# === Cell 1: Imports and Setup ===
import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import gmsh
from mpi4py import MPI

import dolfinx
from dolfinx import fem, default_scalar_type
from dolfinx.io import gmshio
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_vector, set_bc

import ufl
from petsc4py import PETSc

import frustum_analytical as an
import frustum_contact as fc
from frustum_contact import ALPHA, B_FLAT, N_SECTORS, SECTOR_DEG

# === Cell 2: Parameters ===
# Diamond punch (submitted model's values)
E_PUNCH = 1_200_000.0              # MPa
NU_PUNCH = 0.20
H_FACTOR = 2.0                     # punch height = H_factor * b

# Tags for the punch's physical groups
PUNCH_TAG = 2
FACE_TAG = 21          # z = 0, r < b, the flat end on the substrate
FLANK_TAG = 22         # cone flank (FEC) or side wall (FP)
TOP_TAG = 23           # z = H, pushed down by the shaft
PUNCH_SYM_X_TAG = 24   # plane x = 0, u_x = 0
PUNCH_SYM_Y_TAG = 25   # plane y = 0, u_y = 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Elastic FEC / FP punch contact FEM (90-deg sector)")
    parser.add_argument("--L-factor", type=float, default=100.0,
                        help="substrate radius = height = L_factor * b")
    parser.add_argument("--hmin-nm", type=float, default=2.0,
                        help="element size at the r = b edge ring of both bodies (nm)")
    parser.add_argument("--growth", type=float, default=0.25,
                        help="element size increase per unit distance from the edge ring")
    parser.add_argument("--band-nm", type=float, default=0.0,
                        help="width of the strip b < r < b + band kept at the edge element size on the "
                             "substrate's surface and the frustum's flank (nm)")
    parser.add_argument("--hmax-factor", type=float, default=0.2,
                        help="substrate's largest element as a fraction of L_factor * b")
    parser.add_argument("--punch-hmax-factor", type=float, default=0.05,
                        help="punch's largest element as a fraction of b")
    parser.add_argument("--E-punch-gpa", type=float, default=E_PUNCH / 1e3)
    parser.add_argument("--nu-punch", type=float, default=NU_PUNCH)
    parser.add_argument("--E-substrate-gpa", type=float, default=fc.E_SUBSTRATE / 1e3)
    parser.add_argument("--nu-substrate", type=float, default=fc.NU_SUBSTRATE)
    parser.add_argument("--depths-nm", type=str, default=None,
                        help="comma-separated displacements of the punch's top (nm); default: every 100 nm "
                             f"up to the {100 * an.SMALL_STRAIN_LIMIT:g} %% small-strain limit, then the limit")
    parser.add_argument("--punches", type=str, default="fp,fec",
                        help="elastic punches to run on the shared substrate mesh: fp, fec or fp,fec")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange degree of the displacements")
    parser.add_argument("--kappa0", type=float, default=1e3,
                        help="dimensionless penalty, kappa = kappa0 * E / h")
    parser.add_argument("--solver", choices=["gamg", "mumps"], default="gamg",
                        help="linear solver of both bodies: CG + smoothed-aggregation AMG, or MUMPS LU")
    parser.add_argument("--rtol", type=float, default=1e-8,
                        help="coupling tolerance on the punch's shortening, max|c_new - c| / max|c_new|")
    parser.add_argument("--mesh-algo3d", type=int, default=1,
                        help="gmsh Mesh.Algorithm3D (1 = Delaunay, 10 = HXT)")
    parser.add_argument("--out-dir", type=str, default="results_elastic_punch")
    return parser.parse_args(argv)


# === Cell 3: Mesh Generation ===
def build_punch_mesh(punch, H_factor, h_min, growth, comm, h_max_factor=0.05, algo3d=1, band=0.0):
    """
    The punch on the substrate's 90-degree sector: the cylinder r <= b (FP)
    or the frustum r <= b + z tan(alpha) (FEC), 0 <= z <= H = H_factor * b,
    its flat end on the substrate's top surface. Element size
    h = h_min + growth * (distance from the edge ring r = b, z = 0), as on the
    substrate, or for the frustum with band > 0 from the strip of flank over
    b <= r <= b + band, which the substrate's contact edge can reach. The
    cylinder's side wall never touches the substrate and takes no band.
    Elements are at most h_max_factor * b: flat facets cut the curved wall
    short and tilt off it, which shortens a uniformly loaded cylinder more
    than p H / E, by 0.02-0.07 % at 0.05 b and 0.07-0.22 % at 0.1 b.
    """
    assert punch in ("fp", "fec"), punch
    H = H_factor * B_FLAT
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    if comm.rank == 0:
        gmsh.model.add(f"{punch}_punch_sector")
        occ = gmsh.model.occ
        angle = np.radians(SECTOR_DEG)
        if punch == "fec":
            body = occ.addCone(0, 0, 0, 0, 0, H, B_FLAT, B_FLAT + H * np.tan(ALPHA), angle=angle)
        else:
            body = occ.addCylinder(0, 0, 0, 0, 0, H, B_FLAT, angle=angle)
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [body], PUNCH_TAG)
        gmsh.model.setPhysicalName(3, PUNCH_TAG, "Diamond_Punch")

        # Classify boundary surfaces by center of mass
        tol = 1e-6 * H
        groups = {FACE_TAG: [], FLANK_TAG: [], TOP_TAG: [], PUNCH_SYM_X_TAG: [], PUNCH_SYM_Y_TAG: []}
        for dim, tag in gmsh.model.getEntities(dim=2):
            cx, cy, cz = occ.getCenterOfMass(dim, tag)
            if abs(cz) < tol:
                groups[FACE_TAG].append(tag)
            elif abs(cz - H) < tol:
                groups[TOP_TAG].append(tag)
            elif abs(cx) < tol:
                groups[PUNCH_SYM_X_TAG].append(tag)
            elif abs(cy) < tol:
                groups[PUNCH_SYM_Y_TAG].append(tag)
            else:
                groups[FLANK_TAG].append(tag)
        names = {FACE_TAG: "Face_On_Substrate", FLANK_TAG: "Flank", TOP_TAG: "Top_Shaft",
                 PUNCH_SYM_X_TAG: "Symmetry_x0", PUNCH_SYM_Y_TAG: "Symmetry_y0"}
        for tag_id, surfs in groups.items():
            assert len(surfs) == 1, f"surface group {names[tag_id]} has {surfs}"
            gmsh.model.addPhysicalGroup(2, surfs, tag_id)
            gmsh.model.setPhysicalName(2, tag_id, names[tag_id])

        # Size field from the exact distance to the edge ring (r = b, z = 0),
        # or to the flank strip: the segment of length L = band / sin(alpha)
        # from (b, 0) up the flank in the (r, z) plane, with the position t
        # along it clamped to [0, L] as (t + |t|)/2 - (t - L + |t - L|)/2 for MathEval
        rho = "Sqrt(x*x + y*y)"
        if punch == "fec" and band > 0.0:
            s, c, L = np.sin(ALPHA), np.cos(ALPHA), band / np.sin(ALPHA)
            t = f"(({rho} - {B_FLAT})*{s} + z*{c})"
            tc = f"(({t} + Fabs({t}))/2 - ({t} - {L} + Fabs({t} - {L}))/2)"
            distance = f"Sqrt(({rho} - {B_FLAT} - {tc}*{s})^2 + (z - {tc}*{c})^2)"
        else:
            distance = f"Sqrt(({rho} - {B_FLAT})^2 + z*z)"
        field = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(field, "F", f"{h_min} + {growth}*{distance}")
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max_factor * B_FLAT)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", algo3d)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(3)

    domain, cell_tags, facet_tags = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3)
    gmsh.finalize()
    domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
    return domain, cell_tags, facet_tags


# === Cell 4: Verify Mesh Tags ===
def punch_facet_counts(facet_tags, comm):
    return {tag: comm.allreduce(len(facet_tags.find(tag)), op=MPI.SUM)
            for tag in (FACE_TAG, FLANK_TAG, TOP_TAG, PUNCH_SYM_X_TAG, PUNCH_SYM_Y_TAG)}


# === Cell 5: Material Properties ===
@dataclass
class PunchModel:
    """Everything the elastic punch needs: spaces, forms, constraints, solver and its lower surface."""
    punch: str
    domain: object
    V: object
    uh: object
    bcs: list
    A: object
    load: object
    ksp: object
    elastic_form: object
    reactions: object
    top_z_dofs: np.ndarray
    surface_dofs: np.ndarray
    surface_rho: np.ndarray
    surface_area: np.ndarray


def setup_punch(domain, facet_tags, punch, E=E_PUNCH, nu=NU_PUNCH, degree=2, solver="gamg"):
    assert punch in ("fp", "fec"), punch
    comm = domain.comm
    fdim = domain.topology.dim - 1

    # === Cell 6: Governing Equations (Function Space and Variational Formulation) ===
    # Linear elasticity of the punch without body force, loaded by the
    # substrate's contact forces f_i on the z-dofs of its lower surface:
    #   find u:  int sigma(u) : eps(v) dx = sum_i f_i v_z,i  for all admissible v
    V = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    uh = fem.Function(V, name="Punch_displacement")
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    lmbda = fem.Constant(domain, default_scalar_type(E * nu / ((1 + nu) * (1 - 2 * nu))))
    mu = fem.Constant(domain, default_scalar_type(E / (2 * (1 + nu))))

    def epsilon(w):
        return ufl.sym(ufl.grad(w))

    def sigma(w):
        return lmbda * ufl.tr(epsilon(w)) * ufl.Identity(3) + 2.0 * mu * epsilon(w)

    # === Cell 7: Boundary Conditions ===
    # Top (z = H): pushed down uniformly by a rigid shaft, free to slide on it;
    # the punch is solved in the shaft's frame, u_z = 0. Symmetry planes as on
    # the substrate. Lower surface: the contact forces.
    top_z_dofs = fem.locate_dofs_topological(V.sub(2), fdim, facet_tags.find(TOP_TAG))
    bc_top = fem.dirichletbc(default_scalar_type(0.0), top_z_dofs, V.sub(2))
    bc_symx = fem.dirichletbc(default_scalar_type(0.0),
                              fem.locate_dofs_topological(V.sub(0), fdim, facet_tags.find(PUNCH_SYM_X_TAG)),
                              V.sub(0))
    bc_symy = fem.dirichletbc(default_scalar_type(0.0),
                              fem.locate_dofs_topological(V.sub(1), fdim, facet_tags.find(PUNCH_SYM_Y_TAG)),
                              V.sub(1))
    bcs = [bc_top, bc_symx, bc_symy]

    # Lower surface: the flat end, and the frustum's flank. The contact force
    # is vertical and its pressure is per unit area of the substrate, so the
    # surface z-dofs carry projected nodal areas a_i = int phi_i |n_z| ds
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    lower_tags = (FACE_TAG, FLANK_TAG) if punch == "fec" else (FACE_TAG,)
    d_lower = ds(FACE_TAG) + ds(FLANK_TAG) if punch == "fec" else ds(FACE_TAG)
    n = ufl.FacetNormal(domain)
    nodal_area = assemble_vector(fem.form(abs(n[2]) * v[2] * d_lower))
    nodal_area.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    lower_z_dofs = fem.locate_dofs_topological(V.sub(2), fdim,
                                               np.concatenate([facet_tags.find(tag) for tag in lower_tags]))
    n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    surface_dofs = lower_z_dofs[lower_z_dofs < n_owned]
    surface_rho = np.hypot(*V.tabulate_dof_coordinates()[surface_dofs // 3, :2].T)
    surface_area = nodal_area.array_r[surface_dofs].copy()
    nodal_area.destroy()

    # === Cell 8: Solver ===
    # The operator does not change between loads: assembled, and set up or
    # factorized, once
    A = assemble_matrix(fem.form(ufl.inner(sigma(u), epsilon(v)) * ufl.dx), bcs=bcs)
    A.assemble()
    A.setNearNullSpace(fc.build_nullspace(V))
    ksp = fc.create_ksp(comm, f"punch_{punch}_{id(uh)}_", solver)
    ksp.setOperators(A)
    elastic_form = fem.form(ufl.inner(sigma(uh), epsilon(v)) * ufl.dx)

    return PunchModel(
        punch=punch, domain=domain, V=V, uh=uh, bcs=bcs, A=A, load=create_vector(elastic_form), ksp=ksp,
        elastic_form=elastic_form, reactions=create_vector(elastic_form), top_z_dofs=top_z_dofs,
        surface_dofs=surface_dofs, surface_rho=surface_rho, surface_area=surface_area)


def set_ring_forces(model, nodes, forces):
    """
    Load the lower surface with the ring forces F_k, the substrate's contact
    force on each ring hat of the sector (upward on the punch): the ring
    pressures F_k / A_k on the punch's projected ring areas A_k, interpolated
    by the hats to the surface nodes,
        f_i = a_i sum_k N_k(r_i) F_k / A_k,
    so the nodal forces add up to sum_k F_k.
    """
    comm = model.domain.comm
    nodes, forces = np.asarray(nodes, dtype=float), np.asarray(forces, dtype=float)
    area = fc.hat_sums(model.surface_rho, model.surface_area, nodes, comm)
    reached = area > 1e-9 * area.max()          # not just the round-off of nodes on the rim r = b
    if np.any(forces[~reached] != 0.0):
        raise ValueError("ring forces on rings beyond the punch's lower surface")
    p_ring = np.divide(forces, area, out=np.zeros_like(forces), where=reached)
    inside = model.surface_rho <= nodes[-1] * (1 + 1e-9)
    with model.load.localForm() as loc:
        loc.set(0.0)
    model.load.array[model.surface_dofs] = np.where(
        inside, model.surface_area * np.interp(model.surface_rho, nodes, p_ring), 0.0)


def solve_punch(model):
    """Solve the punch under its current load; returns the load the shaft carries, F_top (full punch)."""
    comm = model.domain.comm
    set_bc(model.load, model.bcs)
    model.ksp.solve(model.load, model.uh.x.petsc_vec)
    if model.ksp.getConvergedReason() <= 0:
        raise RuntimeError(f"punch solve failed, KSP reason {model.ksp.getConvergedReason()}")
    model.uh.x.scatter_forward()
    # The shaft's reaction: minus the elastic forces at the top z-dofs
    with model.reactions.localForm() as loc:
        loc.set(0.0)
    assemble_vector(model.reactions, model.elastic_form)
    model.reactions.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    n_owned = model.V.dofmap.index_map.size_local * model.V.dofmap.index_map_bs
    owned_top = model.top_z_dofs[model.top_z_dofs < n_owned]
    return {"F_top": -N_SECTORS * comm.allreduce(model.reactions.array_r[owned_top].sum(), op=MPI.SUM)}


# === Cell 9: Post-processing (lower-surface profile) ===
def surface_profile(model, nodes):
    """
    Ring averages of the lower surface's upward displacement, the punch's
    shortening below its top, c_k = sum_i N_k(r_i) a_i u_i / A_k with the
    weights of set_ring_forces, so that sum_k F_k c_k = sum_i f_i u_i.
    Returns the averages and the sector's projected ring areas
    A_k = sum_i N_k(r_i) a_i, on every rank.
    """
    comm = model.domain.comm
    nodes = np.asarray(nodes, dtype=float)
    u_z = model.uh.x.array[model.surface_dofs]
    moment = fc.hat_sums(model.surface_rho, model.surface_area * u_z, nodes, comm)
    area = fc.hat_sums(model.surface_rho, model.surface_area, nodes, comm)
    return np.divide(moment, area, out=np.zeros_like(moment), where=area > 0.0), area


# === Cell 10: Coupled Solve ===
def solve_coupled(substrate, punch, depth, nodes, rise=None, rtol=1e-8, max_it=30, aitken=True, log=None):
    """
    Press the punch's top to depth D: alternate the substrate's contact solve
    with the punch surface raised by the punch's shortening c (ring values at
    the nodes), and the punch's solve under the substrate's ring forces, until
    the shortening the forces produce, c_new, matches the one that produced
    them, max|c_new - c| <= rtol max|c_new| (a Dirichlet-Neumann iteration).
    Unrelaxed, each pass shrinks the misfit c_new - c by the ratio of the
    punch's compliance to the substrate's for its slowest shape (0.44 for the
    diamond cylinder on steel, at its corner); each pass instead moves c by
    omega (c_new - c), omega = 1 on the first and then Aitken's factor
    (Kuttler & Wall 2008, Comput. Mech. 43:61), which converges in one step
    on a linear map with a single rate. Starts from rise (zero: the rigid
    punch) and the substrate's current displacement. The nodes must reach past
    the contact edge, so that the punch carries the whole contact force.
    Returns solve_depth's results at the last pass, the shaft's load F_top,
    the punch's shortening under the last forces (rise), and the passes,
    Newton iterations and relative misfit of each pass. log, if given, is
    called with a line on each pass.
    """
    nodes = np.asarray(nodes, dtype=float)
    c = np.zeros(len(nodes)) if rise is None else np.array(rise, dtype=float)
    omega, misfit_prev, history, newton = 1.0, None, [], 0
    for it in range(1, max_it + 1):
        t0 = time.perf_counter()
        fc.set_punch_rise(substrate, nodes, c)
        res = fc.solve_depth(substrate, depth)
        newton += res["newton_iterations"]
        p, area = fc.ring_pressure(substrate, nodes)
        forces = p * area
        # The hats drop the nodal forces past the last node
        if not np.isclose(N_SECTORS * forces.sum(), res["F"], rtol=1e-9, atol=0.0):
            raise ValueError(f"contact past the last ring node at depth {depth}: its force would miss the punch")
        set_ring_forces(punch, nodes, forces)
        top = solve_punch(punch)
        c_new, _ = surface_profile(punch, nodes)
        misfit = c_new - c
        scale = np.max(np.abs(c_new))
        history.append(float(np.max(np.abs(misfit)) / scale) if scale > 0.0 else 0.0)
        if log is not None:
            log(f"    pass {it}: misfit {history[-1]:.1e}, {res['newton_iterations']} Newton its, "
                f"F = {res['F']:.7g} uN, {time.perf_counter() - t0:.0f} s")
        if history[-1] <= rtol:
            break
        if aitken and misfit_prev is not None:
            change = misfit - misfit_prev
            norm2 = np.dot(change, change)
            if norm2 > 0.0:                      # equal successive misfits: keep the last factor
                omega = -omega * np.dot(misfit_prev, change) / norm2
        c = c + omega * misfit
        misfit_prev = misfit
    else:
        raise RuntimeError(f"coupling did not converge in {max_it} passes at depth {depth}")
    res.update(F_top=top["F_top"], rise=c_new, newton_iterations=newton,
               coupling_iterations=it, coupling_misfit=history)
    return res


# === Cell 11: Depth Sweep and Save Results ===
def main(argv=None):
    args = parse_args(argv)
    comm = MPI.COMM_WORLD

    def log(*msg):
        if comm.rank == 0:
            print(*msg, flush=True)

    h_min, band = 1e-3 * args.hmin_nm, 1e-3 * args.band_nm
    D_limit = an.small_strain_depth(B_FLAT)
    if args.depths_nm is None:
        D_limit_nm = np.floor(1e4 * D_limit) / 10.0                  # 842.5 nm, rounded down
        depths_nm = [*np.arange(100.0, D_limit_nm, 100.0), D_limit_nm]
    else:
        depths_nm = [float(s) for s in args.depths_nm.split(",")]
    depths = np.array(sorted(set(depths_nm))) * 1e-3
    punches = [p.strip() for p in args.punches.split(",") if p.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    E_s, nu_s, E_p, nu_p = 1e3 * args.E_substrate_gpa, args.nu_substrate, 1e3 * args.E_punch_gpa, args.nu_punch
    E_star_s, E_star_p = an.reduced_modulus(E_s, nu_s), an.reduced_modulus(E_p, nu_p)
    H = H_FACTOR * B_FLAT

    log(f"DOLFINx {dolfinx.__version__}, {comm.size} MPI process(es)")
    log("Geometry parameters:")
    log(f"  Punch: elastic, flat-tip radius b = {B_FLAT} um, half-angle {fc.HALF_ANGLE_DEG} deg, "
        f"{H_FACTOR:g} b = {H:.3f} um tall, top pushed down uniformly")
    log(f"  Substrate: {SECTOR_DEG:.0f}-deg sector, R = H = {args.L_factor:g} b = {args.L_factor*B_FLAT:.1f} um")
    log(f"  Punch: E = {E_p/1e3:g} GPa, nu = {nu_p}, E* = {E_star_p/1e3:.2f} GPa; "
        f"substrate: E = {E_s/1e3:g} GPa, nu = {nu_s}, E* = {E_star_s/1e3:.2f} GPa")
    log(f"  Mesh: h = {args.hmin_nm:g} nm + {args.growth} x distance from the edge ring"
        + (f" and the {args.band_nm:g} nm flank band" if band > 0 else "")
        + f", P{args.degree}; punch elements <= {args.punch_hmax_factor:g} b")
    log(f"  Contact: penalty kappa0 = {args.kappa0:g}; coupling rtol {args.rtol:g}; "
        f"top displacements {', '.join(f'{1e3*d:g}' for d in depths)} nm")

    t0 = time.perf_counter()
    domain, _, facet_tags = fc.build_mesh(args.L_factor, h_min, args.growth, comm, h_max_factor=args.hmax_factor,
                                          algo3d=args.mesh_algo3d, band=band)
    t_mesh = time.perf_counter() - t0
    num_cells = domain.topology.index_map(3).size_global
    log(f"\nSubstrate mesh: {num_cells} tetrahedra, {domain.topology.index_map(0).size_global} vertices "
        f"({t_mesh:.1f} s)")

    # Ring nodes over the punch's lower surface, the same at every depth: the
    # face, and the frustum's flank past the deepest contact edge (the
    # handbook's, four elements on, as in frustum_contact.py), at least 50 nm
    a_last = an.radius_from_depth(depths[-1], B_FLAT, ALPHA)
    r_far = max(B_FLAT + 0.05, a_last + 4.0 * (h_min + args.growth * (a_last - B_FLAT)))
    r_line, theta_line = fc.profile_radii(args.L_factor), np.radians(45.0)
    edge_thetas = np.radians(np.arange(0.5, 90.0, 1.0))        # rays for the frustum's contact edge
    results, punch_mesh_info, num_dofs, start = {}, {}, None, None
    for punch in punches:
        log(f"\n=== {'Flat-ended cone (FEC)' if punch == 'fec' else 'Cylindrical flat punch (FP)'} ===")
        t0 = time.perf_counter()
        punch_domain, _, punch_ft = build_punch_mesh(punch, H_FACTOR, h_min, args.growth, comm,
                                                     h_max_factor=args.punch_hmax_factor,
                                                     algo3d=args.mesh_algo3d, band=band)
        substrate = fc.setup_model(domain, facet_tags, punch, degree=args.degree, kappa0=args.kappa0,
                                   solver=args.solver, E=E_s, nu=nu_s)
        elastic = setup_punch(punch_domain, punch_ft, punch, E=E_p, nu=nu_p, degree=args.degree, solver=args.solver)
        num_dofs = substrate.V.dofmap.index_map.size_global * substrate.V.dofmap.index_map_bs
        punch_mesh_info[punch] = {"cells": int(punch_domain.topology.index_map(3).size_global),
                                  "dofs": int(elastic.V.dofmap.index_map.size_global * elastic.V.dofmap.index_map_bs)}
        log(f"  Punch mesh: {punch_mesh_info[punch]['cells']} tetrahedra; DOFs: substrate {num_dofs}, "
            f"punch {punch_mesh_info[punch]['dofs']} ({time.perf_counter() - t0:.1f} s)")
        nodes = (fc.ring_nodes(h_min, args.growth) if punch == "fp"
                 else fc.ring_nodes(h_min, args.growth, r_out=r_far, band=band))
        rise, D_prev = None, None
        if punch == "fec" and start is not None:
            # The flat punch's solution with its rise, constant past the flat edge
            fp_uh, D_prev, fp_nodes, fp_rise = start
            fc.set_punch_rise(substrate, fp_nodes, fp_rise)
            fc.start_from(substrate, fp_uh, D_prev)
            rise = np.interp(nodes, fp_nodes, fp_rise)
            log("  First depth starts from the flat punch's solution")
        R_top = B_FLAT if punch == "fp" else B_FLAT + H * np.tan(ALPHA)      # radius at the top
        rows = []
        for D in depths:
            if rise is not None:
                rise = rise * D / D_prev        # the shortening scales with the depth, as the displacement does
            t_solve = time.perf_counter()
            res = solve_coupled(substrate, elastic, D, nodes, rise=rise, rtol=args.rtol, log=log)
            t_solve = time.perf_counter() - t_solve
            rise, D_prev = res["rise"], D
            p_ring, ring_area = fc.ring_pressure(substrate, nodes)
            forces = p_ring * ring_area
            w = fc.surface_displacement(substrate, np.array([0.0, B_FLAT]), theta_line)
            row = {
                "D_um": float(D),
                "F_uN": float(res["F"]),
                "F_top_uN": float(res["F_top"]),
                "F_bottom_uN": float(res["F_bottom"]),
                "shaft_balance_rel": float(res["F_top"] / res["F"] - 1.0),
                "force_balance_rel": float(res["F_bottom"] / res["F"] - 1.0),
                "indentation_axis_um": float(w[0]),
                "indentation_edge_um": float(w[1]),
                "shortening_axis_um": float(rise[0]),
                "shortening_edge_um": float(np.interp(B_FLAT, nodes, rise)),
                "shortening_mean_um": float(np.dot(forces, rise) / forces.sum()),
                "shaft_uniaxial_um": float(res["F"] * H / (np.pi * E_p * B_FLAT * R_top)),
                "contact_radius_um": res["contact_radius"],
                "contact_area_change_rel": float(res["contact_area"] / (np.pi * B_FLAT**2) - 1.0),
                "max_penetration_um": float(res["max_penetration"]),
                "coupling_iterations": int(res["coupling_iterations"]),
                "coupling_misfit": float(res["coupling_misfit"][-1]),
                "newton_iterations": int(res["newton_iterations"]),
                "solve_time_s": float(t_solve),
            }
            extra = {}
            if punch == "fec":
                try:
                    edges = fc.contact_edge(substrate, np.arange(B_FLAT - 5.0 * h_min, nodes[-1], 0.01 * h_min),
                                            edge_thetas)
                except ValueError as err:                 # keep the sweep; the row shows NaN
                    log(f"    WARNING: contact edge not measured: {err}")
                    edges = np.full(len(edge_thetas), np.nan)
                row.update({"contact_edge_um": float(edges.mean()), "contact_edge_sd_um": float(edges.std()),
                            "contact_edge_min_um": float(edges.min()), "contact_edge_max_um": float(edges.max())})
                extra = {"edge_theta_rad": edge_thetas, "edge_um": edges}
            rows.append(row)
            log(f"  D = {1e3*D:6g} nm: F = {res['F']/1e3:10.4f} mN; substrate indented {1e3*w[0]:.3f} nm at the axis, "
                f"{1e3*w[1]:.3f} nm at the edge; punch shortened {1e3*rise[0]:.3f} / "
                f"{1e3*row['shortening_edge_um']:.3f} nm (load-weighted {1e3*row['shortening_mean_um']:.3f}, "
                f"shaft {1e3*row['shaft_uniaxial_um']:.3f}); {res['coupling_iterations']} passes, "
                f"{res['newton_iterations']} Newton its, {t_solve:.0f} s")
            if punch == "fec":
                log(f"    contact edge on {len(edge_thetas)} rays: a - b = {1e3*(row['contact_edge_um']-B_FLAT):.3f} nm "
                    f"(sd {1e3*row['contact_edge_sd_um']:.3f})")

            w_line = fc.surface_displacement(substrate, r_line, theta_line)
            if comm.rank == 0:
                np.savez_compressed(os.path.join(args.out_dir, f"profile_{punch}_D{1e3*D:g}nm.npz"),
                                    r_um=r_line, theta_rad=theta_line, w_um=w_line, D_um=D,
                                    rho_ring_um=nodes, ring_force_uN=forces, ring_area_um2=ring_area,
                                    p_ring_MPa=p_ring, rise_um=rise,
                                    coupling_misfit=np.array(res["coupling_misfit"]), **extra)
        results[punch] = rows
        if punch == "fp":
            start = (substrate.uh, D_prev, nodes, rise)
        for obj in (substrate.ksp, substrate.A, elastic.ksp, elastic.A):     # free them before the next punch
            obj.destroy()

    if comm.rank == 0:
        summary = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model": "elastic punch, frictionless non-bonded penalty contact, Dirichlet-Neumann coupling "
                     "with Aitken relaxation",
            "geometry": {"b_um": B_FLAT, "half_angle_deg": fc.HALF_ANGLE_DEG, "sector_deg": SECTOR_DEG,
                         "L_factor": args.L_factor, "R_um": args.L_factor * B_FLAT,
                         "H_um": args.L_factor * B_FLAT, "punch_height_um": H},
            "material": {"substrate": {"E_MPa": E_s, "nu": nu_s, "E_star_MPa": E_star_s},
                         "punch": {"E_MPa": E_p, "nu": nu_p, "E_star_MPa": E_star_p}},
            "small_strain": {"measure": "mean contact strain p_m / E*",
                             "limit": an.SMALL_STRAIN_LIMIT, "D_limit_um": float(D_limit)},
            "boundary_conditions": {"bottom": "fixed", "side": "traction-free",
                                    "symmetry": "u_x = 0 on x = 0, u_y = 0 on y = 0",
                                    "contact": "frictionless unilateral contact with the punch's lower surface",
                                    "punch_top": "u_z = 0 in the shaft's frame (top displacement D imposed through the "
                                                 "substrate's obstacle), free to slide (rigid shaft)"},
            "mesh": {"element": f"P{args.degree} tetrahedron", "cells": int(num_cells), "dofs": int(num_dofs),
                     "punch": punch_mesh_info, "h_min_um": h_min, "growth": args.growth, "band_um": band,
                     "h_max_um": args.hmax_factor * args.L_factor * B_FLAT,
                     "punch_h_max_um": args.punch_hmax_factor * B_FLAT, "mesh_time_s": t_mesh},
            "contact": {"method": "penalty", "kappa0": args.kappa0},
            "coupling": {"rtol": args.rtol, "relaxation": "Aitken", "ring_r_out_um": r_far},
            "solver": {"linear": args.solver, "mpi_ranks": comm.size},
            "results": results,
        }
        with open(os.path.join(args.out_dir, "simulation_parameters.json"), "w") as f:
            json.dump(summary, f, indent=2)
        lines = ["punch,D_nm,F_mN,w_axis_nm,w_edge_nm,c_axis_nm,c_edge_nm,c_mean_nm,shaft_nm,passes,newton_its,a_edge_um"]
        for punch, rows in results.items():
            for row in rows:
                a_edge = f"{row['contact_edge_um']:.6f}" if "contact_edge_um" in row else ""
                lines.append(f"{punch},{1e3*row['D_um']:g},{row['F_uN']/1e3:.8g},{1e3*row['indentation_axis_um']:.6g},"
                             f"{1e3*row['indentation_edge_um']:.6g},{1e3*row['shortening_axis_um']:.6g},"
                             f"{1e3*row['shortening_edge_um']:.6g},{1e3*row['shortening_mean_um']:.6g},"
                             f"{1e3*row['shaft_uniaxial_um']:.6g},{row['coupling_iterations']},"
                             f"{row['newton_iterations']},{a_edge}")
        with open(os.path.join(args.out_dir, "load_depth.csv"), "w") as f:
            f.write("\n".join(lines) + "\n")
        if "fp" in results and "fec" in results:
            log(f"\n  {'D (nm)':>7} {'FEC/FP-1 % at the same D':>25} {'at the same axis indentation':>29}")
            for rf, rc in zip(results["fp"], results["fec"]):
                same_w = (rc["F_uN"] / rc["indentation_axis_um"]) / (rf["F_uN"] / rf["indentation_axis_um"])
                log(f"  {1e3*rf['D_um']:7g} {100*(rc['F_uN']/rf['F_uN']-1):25.4f} {100*(same_w-1):29.4f}")
        log(f"\n✓ Results saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
