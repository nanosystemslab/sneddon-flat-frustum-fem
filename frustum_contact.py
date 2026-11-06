"""
Rigid frustum (flat-ended cone, FEC) and rigid cylindrical flat punch (FP)
pressed into an elastic substrate with frictionless, non-bonded contact,
on a 90-degree sector of quadratic tetrahedra at the nanoindenter probe scale.

Same structure as frustum.py / flat_punch.py:
    mesh -> governing equations -> boundary conditions -> solver -> post-processing

Changes from frustum.py (JMR revision):
  - The punch is rigid and is not meshed. Contact is the unilateral
    (Signorini) condition u_z <= g(r) on the substrate surface, with g the
    punch surface at depth D. It is frictionless and non-bonded, and the
    solver finds the contact area. The condition is enforced with the penalty
    method, contact pressure p = kappa <u_z - g>_+ with kappa = kappa0 E / h,
    and solved by semismooth Newton iteration.
  - Probe scale (b = 10.728 um), no rescaling. Units: um, uN, MPa.
  - Displacement control: D is prescribed and the load is the integral of
    the contact pressure.
  - Depths stay within small strain: mean contact strain p_m / E* <= 5 %,
    which the flat punch reaches first, at D = 0.025 pi b = 842.6 nm (runs stop at 842.5 nm).
  - A 90-degree sector with symmetry planes x = 0 and y = 0 replaces the full
    cylinder, since the loading is axisymmetric.
  - Large substrate, R = H = L_factor * b, for the domain-size study.
  - Reference solution: the handbook truncated cone (frustum_analytical.py).

Run (local or Koa, serial or MPI):
    python frustum_contact.py --L-factor 100 --hmin-nm 2 --growth 0.3 --band-nm 12   # the paper's mesh at 2 nm
    mpirun -n 16 python frustum_contact.py --out-dir results_frustum_contact/L100
"""

# === Cell 1: Imports and Setup ===
import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import gmsh
from mpi4py import MPI

import dolfinx
from dolfinx import fem, geometry, io, la, default_scalar_type
from dolfinx.io import gmshio
from dolfinx.fem.petsc import (apply_lifting, assemble_matrix, assemble_vector,
                               create_matrix, create_vector, set_bc)

import ufl
from petsc4py import PETSc

import frustum_analytical as an

# === Cell 2: Parameters ===
# Units: lengths in um, forces in uN, stresses in MPa (uN/um^2 = MPa)

# Punch geometry (probe scale)
B_FLAT = 10.728                    # um, flat-tip radius (face diameter 21.456 um)
HALF_ANGLE_DEG = 30.0              # cone half-angle from the indenter axis (60 deg full cone)
ALPHA = np.radians(HALF_ANGLE_DEG)
COT_ALPHA = 1.0 / np.tan(ALPHA)

# Substrate: 90-degree sector of a cylinder, top surface at z = 0
SECTOR_DEG = 90.0
N_SECTORS = 360.0 / SECTOR_DEG     # sector load -> full-punch load

# Steel substrate
E_SUBSTRATE = 200_000.0            # MPa
NU_SUBSTRATE = 0.28

# Contact quadrature (P2 trace times penalty kink)
CONTACT_QUADRATURE_DEGREE = 6

# Tags for physical groups
SUBSTRATE_TAG = 1
BOTTOM_TAG = 10        # z = -H, fixed
TOP_INNER_TAG = 11     # z = 0, r < b (under the flat end)
TOP_OUTER_TAG = 12     # z = 0, r > b
SYM_X_TAG = 13         # plane x = 0, u_x = 0
SYM_Y_TAG = 14         # plane y = 0, u_y = 0
SIDE_TAG = 15          # r = R, traction-free


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Rigid FEC / FP punch contact FEM (90-deg sector)")
    parser.add_argument("--L-factor", type=float, default=100.0,
                        help="substrate radius = height = L_factor * b")
    parser.add_argument("--hmin-nm", type=float, default=2.0,
                        help="element size at the r = b edge ring (nm)")
    parser.add_argument("--growth", type=float, default=0.25,
                        help="element size increase per unit distance from the edge ring")
    parser.add_argument("--band-nm", type=float, default=0.0,
                        help="width of the surface strip b < r < b + band kept at the edge element size, "
                             "so the frustum's contact edge on the cone flank is resolved (nm)")
    parser.add_argument("--hmax-factor", type=float, default=0.2,
                        help="largest element size as a fraction of L_factor * b")
    parser.add_argument("--depths-nm", type=str, default=None,
                        help="comma-separated indentation depths (nm); default: every 100 nm up to "
                             f"the {100 * an.SMALL_STRAIN_LIMIT:g} %% small-strain limit, then the limit")
    parser.add_argument("--punches", type=str, default="fp,fec",
                        help="rigid punches to run on the shared mesh: fp, fec or fp,fec")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange degree of the displacement")
    parser.add_argument("--kappa0", type=float, default=1e3,
                        help="dimensionless penalty, kappa = kappa0 * E / h")
    parser.add_argument("--solver", choices=["gamg", "mumps"], default="gamg",
                        help="linear solver: CG + smoothed-aggregation AMG, or MUMPS LU")
    parser.add_argument("--export-depth-nm", type=float, default=None,
                        help="depth whose fields are written to XDMF (default: the deepest; <= 0 disables)")
    parser.add_argument("--mesh-algo3d", type=int, default=1,
                        help="gmsh Mesh.Algorithm3D (1 = Delaunay, 10 = HXT)")
    parser.add_argument("--out-dir", type=str, default="results_frustum_contact")
    return parser.parse_args(argv)


# === Cell 3: Mesh Generation ===
def build_mesh(L_factor, h_min, growth, comm, h_max_factor=0.2, algo3d=1, band=0.0, band_inner=0.0,
               sector_deg=SECTOR_DEG):
    """
    Quarter cylinder R = H = L_factor * b with the circle r = b imprinted on
    the top face, so the flat-to-cone junction of the punch lies on mesh edges.
    Element size h = h_min + growth * (distance from the edge ring r = b, z = 0),
    or with band > 0, from the surface strip b <= r <= b + band, z = 0, where
    the frustum's contact edge moves onto the cone flank. band_inner extends
    that strip inward, to b - band_inner, over a rounded edge. sector_deg = 180
    gives the half cylinder y >= 0 that a tilt about the y axis needs, with the
    single symmetry plane y = 0.
    """
    R = H = L_factor * B_FLAT
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    if comm.rank == 0:
        gmsh.model.add("rigid_punch_sector")
        occ = gmsh.model.occ
        substrate = occ.addCylinder(0, 0, -H, 0, 0, H, R, angle=np.radians(sector_deg))
        ring = occ.addCircle(0, 0, 0, B_FLAT, angle1=0.0, angle2=np.radians(sector_deg))
        occ.fragment([(3, substrate)], [(1, ring)])
        occ.synchronize()

        volumes = gmsh.model.getEntities(dim=3)
        assert len(volumes) == 1, f"expected one substrate volume, got {volumes}"
        gmsh.model.addPhysicalGroup(3, [volumes[0][1]], SUBSTRATE_TAG)
        gmsh.model.setPhysicalName(3, SUBSTRATE_TAG, "Substrate")

        # Classify boundary surfaces by center of mass
        tol = 1e-6 * R
        groups = {BOTTOM_TAG: [], TOP_INNER_TAG: [], TOP_OUTER_TAG: [],
                  SYM_X_TAG: [], SYM_Y_TAG: [], SIDE_TAG: []}
        for dim, tag in gmsh.model.getEntities(dim=2):
            cx, cy, cz = occ.getCenterOfMass(dim, tag)
            if abs(cz) < tol:
                groups[TOP_INNER_TAG if np.hypot(cx, cy) < B_FLAT else TOP_OUTER_TAG].append(tag)
            elif abs(cz + H) < tol:
                groups[BOTTOM_TAG].append(tag)
            elif sector_deg < 180.0 and abs(cx) < tol:
                groups[SYM_X_TAG].append(tag)
            elif abs(cy) < tol:
                groups[SYM_Y_TAG].append(tag)
            else:
                groups[SIDE_TAG].append(tag)
        names = {BOTTOM_TAG: "Bottom_Fixed", TOP_INNER_TAG: "Top_Under_Flat",
                 TOP_OUTER_TAG: "Top_Outside_Flat", SYM_X_TAG: "Symmetry_x0",
                 SYM_Y_TAG: "Symmetry_y0", SIDE_TAG: "Side_Free"}
        if sector_deg >= 180.0:
            del groups[SYM_X_TAG]
        for tag_id, surfs in groups.items():
            # The half cylinder's plane y = 0 is its two cut faces, on either side of the axis
            n_expected = 2 if (sector_deg >= 180.0 and tag_id == SYM_Y_TAG) else 1
            assert len(surfs) == n_expected, f"surface group {names[tag_id]} has {surfs}"
            gmsh.model.addPhysicalGroup(2, surfs, tag_id)
            gmsh.model.setPhysicalName(2, tag_id, names[tag_id])

        # Size field from the exact distance to the edge ring (r = b, z = 0), or
        # to the strip b - band_inner <= r <= b + band: radial excess max(0, |r - c| - w/2)
        # about the strip's middle c, written (t + |t|)/2 for MathEval
        field = gmsh.model.mesh.field.add("MathEval")
        if band + band_inner > 0.0:
            t = (f"(Fabs(Sqrt(x*x + y*y) - {B_FLAT + 0.5 * (band - band_inner)})"
                 f" - {0.5 * (band + band_inner)})")
            distance = f"Sqrt(({t} + Fabs{t})^2/4 + z*z)"
        else:
            distance = f"Sqrt((Sqrt(x*x + y*y) - {B_FLAT})^2 + z*z)"
        gmsh.model.mesh.field.setString(field, "F", f"{h_min} + {growth}*{distance}")
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max_factor * R)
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
def facet_counts(facet_tags, comm):
    return {tag: comm.allreduce(len(facet_tags.find(tag)), op=MPI.SUM)
            for tag in (BOTTOM_TAG, TOP_INNER_TAG, TOP_OUTER_TAG, SYM_X_TAG, SYM_Y_TAG, SIDE_TAG)}


def edge_aspect_ratio(domain):
    """Longest over shortest straight edge of each local tetrahedron (sqrt 2 for a corner tetrahedron)."""
    n_local = domain.topology.index_map(domain.topology.dim).size_local
    x = domain.geometry.x[domain.geometry.dofmap[:n_local, :4]]
    length = np.stack([np.linalg.norm(x[:, i] - x[:, j], axis=1)
                       for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], axis=1)
    return length.max(axis=1) / length.min(axis=1)


# === Cell 5: Material Properties ===
E_STAR = an.reduced_modulus(E_SUBSTRATE, NU_SUBSTRATE)      # rigid punch


@dataclass
class ContactModel:
    """Everything one punch needs: spaces, forms, constraints and solver."""
    punch: str
    E: float
    nu: float
    domain: object
    V: object
    uh: object
    du: object
    depth: object
    rise: object
    bcs: list
    residual_form: object
    jacobian_form: object
    elastic_form: object
    step: object
    energy_change_form: object
    load_form: object
    area_form: object
    bottom_z_dofs: np.ndarray
    top_z_dofs: np.ndarray
    top_xyz: np.ndarray
    kappa_cells: object
    A: object
    b: object
    reactions: object
    ksp: object
    bb_tree: object
    contact_force_form: object
    contact_forces: object
    ring_dofs: np.ndarray
    ring_rho: np.ndarray
    ring_area: np.ndarray
    ring_phi: np.ndarray = None
    moment_form: object = None
    n_sectors: float = N_SECTORS
    rounding: float = 0.0
    tilt: float = 0.0
    history: list = field(default_factory=list)


def build_nullspace(V):
    """Rigid-body modes of 3D elasticity, the near-nullspace for GAMG (DOLFINx elasticity demo)."""
    bs = V.dofmap.index_map_bs
    length0 = V.dofmap.index_map.size_local
    basis = [la.vector(V.dofmap.index_map, bs=bs, dtype=default_scalar_type) for _ in range(6)]
    b = [vec.array for vec in basis]
    dofs = [V.sub(i).dofmap.list.flatten() for i in range(3)]
    for i in range(3):
        b[i][dofs[i]] = 1.0
    x = V.tabulate_dof_coordinates()
    dofs_block = V.dofmap.list.flatten()
    x0, x1, x2 = x[dofs_block, 0], x[dofs_block, 1], x[dofs_block, 2]
    b[3][dofs[0]] = -x1
    b[3][dofs[1]] = x0
    b[4][dofs[0]] = x2
    b[4][dofs[2]] = -x0
    b[5][dofs[2]] = x1
    b[5][dofs[1]] = -x2
    la.orthonormalize(basis)
    basis_petsc = [PETSc.Vec().createWithArray(vec[: bs * length0], bsize=3, comm=V.mesh.comm)
                   for vec in b]
    return PETSc.NullSpace().create(vectors=basis_petsc)


def create_ksp(comm, prefix, solver):
    """Linear solver, CG + smoothed-aggregation AMG ("gamg") or MUMPS LU ("mumps"), options under prefix."""
    ksp = PETSc.KSP().create(comm)
    ksp.setOptionsPrefix(prefix)
    opts = PETSc.Options()
    if solver == "gamg":
        opts[prefix + "ksp_type"] = "cg"
        opts[prefix + "ksp_rtol"] = 1e-11
        opts[prefix + "ksp_max_it"] = 5000
        opts[prefix + "pc_type"] = "gamg"
        opts[prefix + "pc_gamg_type"] = "agg"
        opts[prefix + "pc_gamg_agg_nsmooths"] = 1
        opts[prefix + "mg_levels_ksp_type"] = "chebyshev"
        opts[prefix + "mg_levels_pc_type"] = "jacobi"
        opts[prefix + "mg_levels_esteig_ksp_type"] = "cg"
    else:
        opts[prefix + "ksp_type"] = "preonly"
        opts[prefix + "pc_type"] = "lu"
        opts[prefix + "pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()
    return ksp


def punch_surface(punch, r, depth):
    """Punch surface height g(r) at depth D (u_z <= g); UFL or NumPy depending on r."""
    if punch == "fec":
        if isinstance(r, np.ndarray):
            return -depth + COT_ALPHA * np.maximum(r - B_FLAT, 0.0)
        return -depth + COT_ALPHA * ufl.max_value(r - B_FLAT, 0.0)
    return -depth + 0.0 * r


def imperfect_surface(punch, x, y, depth, rounding=0.0, tilt=0.0, iterations=None):
    """
    Height of a rounded and tilted rigid punch above the point (x, y) at depth D of
    its face centre, and the radius in the punch's own frame of the point it
    meets there; UFL or NumPy depending on x. rounding is the edge radius (b stays
    the sharp-corner radius, frustum_analytical.rounded_profile). tilt rotates
    the punch about the y axis through the face centre, the leading edge at
    x > 0 going down. In the punch's frame the surface is z' = f(r'), with
        x' = x cos(tilt) - w sin(tilt),  z' = x sin(tilt) + w cos(tilt),  w = z + D,
    implicit in w. Fixed-point iteration from the rotated plane, x' = x / cos(tilt),
    contracts by f' tan(tilt) per step, so the error after n steps is about
    f (f' tan(tilt))^n, which is largest where a flat punch's arc turns vertical.
    A UFL form's cost grows steeply with the nesting, so UFL stops at n = 4, under
    0.2 nm within 100 nm of the corner at 3 deg; NumPy goes on.
    The gap is still measured vertically at reference positions (setup_model).
    """
    numeric = isinstance(x, (np.ndarray, float))
    sqrt, maximum, minimum = (np.sqrt, np.maximum, np.minimum) if numeric else (ufl.sqrt, ufl.max_value, ufl.min_value)
    alpha = ALPHA if punch == "fec" else 0.0
    r1, r2 = an.rounded_arc_limits(B_FLAT, alpha, rounding)

    def height(r):
        if rounding == 0.0:
            return COT_ALPHA * maximum(r - B_FLAT, 0.0) if punch == "fec" else 0.0 * r
        s = minimum(maximum(r - r1, 0.0), r2 - r1)
        arc = rounding - sqrt(maximum(rounding**2 - s**2, 0.0))
        return arc + COT_ALPHA * maximum(r - r2, 0.0) if punch == "fec" else arc

    if tilt == 0.0:
        r = sqrt(x**2 + y**2)
        return -depth + height(r), r
    if iterations is None:
        iterations = 40 if numeric else 4
    c, s_t = np.cos(tilt), np.sin(tilt)
    xp = x / c
    for _ in range(iterations):
        w = (height(sqrt(xp**2 + y**2)) - x * s_t) / c
        xp = x * c - w * s_t
    return -depth + w, sqrt(xp**2 + y**2)


def setup_model(domain, facet_tags, punch, degree=2, kappa0=1e3, solver="gamg", E=E_SUBSTRATE, nu=NU_SUBSTRATE,
                rounding=0.0, tilt=0.0, sector_deg=SECTOR_DEG):
    assert punch in ("fp", "fec"), punch
    comm = domain.comm
    fdim = domain.topology.dim - 1

    # === Cell 6: Governing Equations (Function Space and Variational Formulation) ===
    # Linear elasticity without body force, plus the contact traction of Cell 7:
    #   find u:  int sigma(u) : eps(v) dx + int_Gc p(u) v_z ds = 0  for all admissible v
    V = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    uh = fem.Function(V, name="Displacement")
    du = fem.Function(V)
    v = ufl.TestFunction(V)
    lmbda = fem.Constant(domain, default_scalar_type(E * nu / ((1 + nu) * (1 - 2 * nu))))
    mu = fem.Constant(domain, default_scalar_type(E / (2 * (1 + nu))))

    def epsilon(w):
        return ufl.sym(ufl.grad(w))

    def sigma(w):
        return lmbda * ufl.tr(epsilon(w)) * ufl.Identity(3) + 2.0 * mu * epsilon(w)

    elastic = ufl.inner(sigma(uh), epsilon(v)) * ufl.dx

    # === Cell 7: Boundary Conditions ===
    # Bottom (z = -H): fixed. Side (r = R): traction-free.
    bottom_facets = facet_tags.find(BOTTOM_TAG)
    bc_bottom = fem.dirichletbc(np.zeros(3, dtype=default_scalar_type),
                                fem.locate_dofs_topological(V, fdim, bottom_facets), V)
    bottom_z_dofs = fem.locate_dofs_topological(V.sub(2), fdim, bottom_facets)
    # Symmetry planes: zero normal displacement, free tangential sliding
    bc_symx = (fem.dirichletbc(default_scalar_type(0.0),
                               fem.locate_dofs_topological(V.sub(0), fdim, facet_tags.find(SYM_X_TAG)),
                               V.sub(0)) if sector_deg < 180.0 else None)
    bc_symy = fem.dirichletbc(default_scalar_type(0.0),
                              fem.locate_dofs_topological(V.sub(1), fdim, facet_tags.find(SYM_Y_TAG)),
                              V.sub(1))
    bcs = [bc_bottom, bc_symx, bc_symy] if sector_deg < 180.0 else [bc_bottom, bc_symy]

    # Contact (top, z = 0): frictionless, non-bonded. The surface may not rise
    # above the rigid punch, u_z <= g(r) (gap measured vertically in the
    # reference configuration, as in the half-space theory). Penalty traction
    # p = kappa <u_z - g>_+ with kappa = kappa0 E / h. The FP punch face covers
    # r < b only (its side wall is vertical); the FEC cone continues beyond b.
    # An elastic punch (elastic_punch_contact.py) with its top at depth D also
    # rises by its own shortening, set by set_punch_rise: a field on V, zero
    # for the rigid punch, whose z-dofs line up with those of uh. A rounded or
    # tilted punch (imperfect_surface) keeps the same law. The tilted FP's face
    # projects inside r < b, so it is cut off in the punch's own frame.
    depth = fem.Constant(domain, default_scalar_type(0.0))
    rise = fem.Function(V, name="Punch_rise")
    x = ufl.SpatialCoordinate(domain)
    surface, r_punch = imperfect_surface(punch, x[0], x[1], depth, rounding, tilt)
    g = surface + rise[2]
    on_face = ufl.conditional(ufl.lt(r_punch, B_FLAT), 1.0, 0.0) if (punch == "fp" and tilt != 0.0) else 1.0
    kappa = kappa0 * E / ufl.CellDiameter(domain)
    pressure = kappa * ufl.max_value(uh[2] - g, 0.0) * on_face
    ds_c = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags,
                       metadata={"quadrature_degree": CONTACT_QUADRATURE_DEGREE})
    d_contact = ds_c(TOP_INNER_TAG) + ds_c(TOP_OUTER_TAG) if punch == "fec" else ds_c(TOP_INNER_TAG)
    in_contact = ufl.conditional(ufl.gt(uh[2] - g, 0.0), 1.0, 0.0) * on_face

    residual = elastic + pressure * v[2] * d_contact
    jacobian = ufl.derivative(residual, uh, ufl.TrialFunction(V))

    top_facets = np.concatenate([facet_tags.find(TOP_INNER_TAG), facet_tags.find(TOP_OUTER_TAG)])
    top_z_dofs = fem.locate_dofs_topological(V.sub(2), fdim, top_facets)
    top_xyz = V.tabulate_dof_coordinates()[top_z_dofs // 3]

    DG0 = fem.functionspace(domain, ("DG", 0))
    kappa_cells = fem.Function(DG0)
    kappa_cells.interpolate(fem.Expression(kappa, DG0.element.interpolation_points()))

    # Nodal contact forces int p phi_i ds and nodal areas int phi_i ds of the
    # owned surface z-dofs, for the ring-averaged pressure (ring_pressure)
    n_owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    ring_dofs = top_z_dofs[top_z_dofs < n_owned]
    ring_xy = V.tabulate_dof_coordinates()[ring_dofs // 3, :2]
    ring_rho = np.hypot(*ring_xy.T)
    contact_force_form = fem.form(pressure * v[2] * d_contact)
    nodal_area = assemble_vector(fem.form(v[2] * d_contact))
    nodal_area.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ring_area = nodal_area.array_r[ring_dofs].copy()
    nodal_area.destroy()

    # === Cell 8: Solver ===
    # Semismooth Newton on the penalized problem (solve_depth); each step is a
    # linear elastic solve with the current contact set. The residual is the
    # gradient of the convex energy
    #   Pi(u) = 1/2 int sigma(u) : eps(u) dx + 1/2 int_Gc kappa <u_z - g>_+^2 ds,
    # and each step is shortened until it lowers Pi, since full steps can cycle
    # between contact sets when the penalty is stiff. The energy change along
    # a step, Pi(u + t du) - Pi(u), is integrated pointwise so it does not cancel.
    step = fem.Constant(domain, default_scalar_type(1.0))
    energy_change = ((step * ufl.inner(sigma(uh), epsilon(du))
                      + 0.5 * step**2 * ufl.inner(sigma(du), epsilon(du))) * ufl.dx
                     + 0.5 * kappa * on_face * (ufl.max_value(uh[2] + step * du[2] - g, 0.0)**2
                                                - ufl.max_value(uh[2] - g, 0.0)**2) * d_contact)
    jacobian_form = fem.form(jacobian)
    A = create_matrix(jacobian_form)
    A.setNearNullSpace(build_nullspace(V))
    residual_form = fem.form(residual)
    elastic_form = fem.form(elastic)
    ksp = create_ksp(comm, f"{punch}_{id(uh)}_", solver)

    return ContactModel(
        punch=punch, E=E, nu=nu, domain=domain, V=V, uh=uh, du=du, depth=depth, rise=rise, bcs=bcs,
        residual_form=residual_form, jacobian_form=jacobian_form, elastic_form=elastic_form,
        step=step, energy_change_form=fem.form(energy_change),
        load_form=fem.form(pressure * d_contact), area_form=fem.form(in_contact * d_contact),
        bottom_z_dofs=bottom_z_dofs, top_z_dofs=top_z_dofs, top_xyz=top_xyz,
        kappa_cells=kappa_cells, A=A, b=create_vector(residual_form),
        reactions=create_vector(elastic_form), ksp=ksp,
        bb_tree=geometry.bb_tree(domain, domain.topology.dim),
        contact_force_form=contact_force_form, contact_forces=create_vector(contact_force_form),
        ring_dofs=ring_dofs, ring_rho=ring_rho, ring_area=ring_area,
        ring_phi=np.arctan2(ring_xy[:, 1], ring_xy[:, 0]),
        moment_form=fem.form(pressure * x[0] * d_contact), n_sectors=360.0 / sector_deg,
        rounding=rounding, tilt=tilt)


def set_punch_rise(model, nodes, rise):
    """
    Raise the punch surface by rise(r), linear between the ring nodes (the
    hat functions of ring_pressure) and constant past the last one: an
    elastic punch's shortening below its top, so that its surface is
    g(r) + rise(r) at the depth of its top. Zero, the default, is the rigid
    punch. Applies from the next solve_depth, which starts from the current
    displacement moved with the punch surface by the change of the rise, so
    from the same penetration and contact set. Left behind, the surface
    would fall out of contact under a raised punch. The constrained dofs
    (the fixed base) stay put.
    """
    nodes, rise = np.asarray(nodes, dtype=float), np.asarray(rise, dtype=float)
    change = -model.rise.x.array
    model.rise.interpolate(lambda x: np.vstack([np.zeros_like(x[0]), np.zeros_like(x[0]),
                                                np.interp(np.hypot(x[0], x[1]), nodes, rise)]))
    model.rise.x.scatter_forward()
    change += model.rise.x.array
    for bc in model.bcs:
        bc.set(change)
    model.uh.x.array[:] += change
    model.uh.x.scatter_forward()


def solve_depth(model, D, rtol=1e-9, max_it=50):
    """
    Solve the contact problem at indentation depth D and return the load,
    force balance and contact size. Warm start: the current state scaled by
    the depth ratio about the punch's rise (set_punch_rise), so that the
    penetration scales with the depth. That is exact for the flat punch,
    rigid or raised in proportion to the depth (the penalized problem is
    homogeneous in u, D and the rise), and close for the frustum. The fixed
    base stays put. Each Newton step is halved until it lowers the penalized
    energy enough (Armijo condition). A tilted punch's problem is not homogeneous
    in D, so it extrapolates from its last two depths instead, which is exact
    for a flat punch in full contact (linear in D at fixed tilt).
    """
    comm = model.domain.comm
    D_prev = float(model.depth.value)
    model.depth.value = D
    uh, du = model.uh, model.du
    if model.tilt != 0.0:
        if len(model.history) == 2 and D != model.history[1][0]:      # a repeated depth starts where it ended
            (D0, u0), (D1, u1) = model.history
            uh.x.array[:] = u1 + (D - D1) / (D1 - D0) * (u1 - u0)
    elif D_prev > 0.0:
        about = model.rise.x.array.copy()
        for bc in model.bcs:
            bc.set(about)
        uh.x.array[:] = about + (D / D_prev) * (uh.x.array - about)
    for it in range(1, max_it + 1):
        model.A.zeroEntries()
        assemble_matrix(model.A, model.jacobian_form, bcs=model.bcs)
        model.A.assemble()
        with model.b.localForm() as loc:
            loc.set(0.0)
        assemble_vector(model.b, model.residual_form)
        apply_lifting(model.b, [model.jacobian_form], bcs=[model.bcs], x0=[uh.x.petsc_vec], alpha=-1.0)
        model.b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(model.b, model.bcs, uh.x.petsc_vec, -1.0)
        model.b.scale(-1.0)
        model.ksp.setOperators(model.A)
        model.ksp.solve(model.b, du.x.petsc_vec)
        if model.ksp.getConvergedReason() <= 0:
            raise RuntimeError(f"linear solve failed, KSP reason {model.ksp.getConvergedReason()}")
        du.x.scatter_forward()
        # la.norm reads the array; PETSc's cached norm misses writes through it
        if la.norm(du.x) <= rtol * la.norm(uh.x):
            uh.x.array[:] += du.x.array
            break
        slope = -model.b.dot(du.x.petsc_vec)            # dPi/dt at t = 0 (b holds -residual)
        t = 1.0
        while True:
            model.step.value = t
            if comm.allreduce(fem.assemble_scalar(model.energy_change_form), op=MPI.SUM) <= 1e-4 * t * slope:
                break
            t *= 0.5
            if t < 1e-6:
                raise RuntimeError(f"line search found no energy decrease at D = {D}")
        uh.x.array[:] += t * du.x.array
    else:
        raise RuntimeError(f"Newton did not converge in {max_it} iterations at D = {D}")

    if model.tilt != 0.0:
        model.history = [*(h for h in model.history[-1:] if h[0] != D), (D, uh.x.array.copy())]

    # Load from the contact pressure; force balance from the support reactions
    F = model.n_sectors * comm.allreduce(fem.assemble_scalar(model.load_form), op=MPI.SUM)
    with model.reactions.localForm() as loc:
        loc.set(0.0)
    assemble_vector(model.reactions, model.elastic_form)
    model.reactions.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    n_owned = model.V.dofmap.index_map.size_local * model.V.dofmap.index_map_bs
    owned_bottom = model.bottom_z_dofs[model.bottom_z_dofs < n_owned]
    F_bottom = model.n_sectors * comm.allreduce(model.reactions.array_r[owned_bottom].sum(), op=MPI.SUM)
    area = model.n_sectors * comm.allreduce(fem.assemble_scalar(model.area_form), op=MPI.SUM)
    # The half model's load is mirrored about y = 0, so the moment about the y axis doubles with it.
    # A quarter model integrates x >= 0 only, where nothing cancels, so it has no moment to report.
    moment = (model.n_sectors * comm.allreduce(fem.assemble_scalar(model.moment_form), op=MPI.SUM)
              if model.n_sectors <= 2.0 + 1e-9 else None)

    # Largest nodal penetration of the punch surface
    z_top, r_top = imperfect_surface(model.punch, model.top_xyz[:, 0], model.top_xyz[:, 1], D, model.rounding, model.tilt)
    pen = uh.x.array[model.top_z_dofs] - model.rise.x.array[model.top_z_dofs] - z_top
    if model.punch == "fp":
        pen = pen[r_top <= B_FLAT * (1 + 1e-9)]
    max_pen = comm.allreduce(float(np.max(pen, initial=-np.inf)), op=MPI.MAX)

    return {"F": F, "F_bottom": F_bottom, "M": moment, "contact_area": area,
            "contact_radius": float(np.sqrt(area / np.pi)),
            "max_penetration": max_pen, "newton_iterations": it}


def start_from(model, uh, depth):
    """
    Start the next solve from displacement uh (same mesh) at depth `depth`,
    which solve_depth rescales to the new depth. The frustum starts from the
    flat punch: from zero, Newton first assumes contact wherever the rigid
    cone would penetrate and sheds it only a few points per iteration.
    """
    model.uh.interpolate(uh)
    model.uh.x.scatter_forward()
    model.depth.value = depth


# === Cell 9: Post-processing (surface profiles) ===
def _evaluate(model, func, points):
    """Evaluate func at points (same array on every rank); returns values on every rank."""
    comm = model.domain.comm
    candidates = geometry.compute_collisions_points(model.bb_tree, points)
    colliding = geometry.compute_colliding_cells(model.domain, candidates, points)
    idx, cells = [], []
    for i in range(points.shape[0]):
        links = colliding.links(i)
        if len(links) > 0:
            idx.append(i)
            cells.append(links[0])
    value_size = func.function_space.dofmap.index_map_bs
    local = (func.eval(points[idx], np.asarray(cells, dtype=np.int32)) if idx
             else np.zeros((0, value_size)))
    local = np.reshape(local, (len(idx), value_size))     # eval flattens a single point
    out = np.full((points.shape[0], value_size), np.nan)
    for gidx, gvals in comm.allgather((idx, local)):
        for k, i in enumerate(gidx):
            if np.isnan(out[i, 0]):
                out[i] = gvals[k]
    return out


def _surface_points(r, theta):
    r = np.atleast_1d(np.asarray(r, dtype=float))
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), np.zeros_like(r)])


def displacement_at(model, points):
    """Displacement vectors at points (the same (n, 3) array on every rank), on all ranks."""
    return _evaluate(model, model.uh, np.asarray(points, dtype=float))


def surface_displacement(model, r, theta):
    """Downward surface displacement w = -u_z at radii r along the ray at angle theta."""
    return -displacement_at(model, _surface_points(r, theta))[:, 2]


def contact_pressure(model, r, theta):
    """Penalty contact pressure kappa <u_z - g>_+ at radii r along the ray at angle theta."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    pts = _surface_points(r, theta)
    uz = _evaluate(model, model.uh, pts)[:, 2] - _evaluate(model, model.rise, pts)[:, 2]
    kappa = _evaluate(model, model.kappa_cells, pts)[:, 0]
    z, r_p = imperfect_surface(model.punch, pts[:, 0], pts[:, 1], float(model.depth.value), model.rounding, model.tilt)
    p = kappa * np.maximum(uz - z, 0.0)
    if model.punch == "fp":
        p[r_p > B_FLAT] = 0.0
    return p


def ring_nodes(h_min, growth, r_out=B_FLAT, band=0.0):
    """
    Radii of the ring averages (ring_pressure): from the edge ring r = b
    inward to the axis and outward to r_out, in steps of the element size
    at the node nearer the edge, h = h_min + growth * (distance from the edge
    ring, or from the flank band b <= r <= b + band), so each ring is about
    one element wide. The ring on the axis is at least one element wide too.
    """
    inward, r = [B_FLAT], B_FLAT
    while (r := r - (h_min + growth * (B_FLAT - r))) >= h_min + growth * (B_FLAT - r):
        inward.append(r)
    outward, r = [], B_FLAT
    while r < r_out:
        r += h_min + growth * max(r - B_FLAT - band, 0.0)
        outward.append(r)
    return np.array([0.0, *inward[::-1], *outward])


def hat_sums(rho, values, nodes, comm):
    """
    Sums over all ranks of the values at radii rho weighted by the hat
    functions of the nodes, sum_i N_k(rho_i) values_i, one per node. Radii
    past the last node are left out, except those on it within round-off.
    """
    keep = rho <= nodes[-1] * (1 + 1e-9)       # dofs on the rim r = b round either way
    rho = np.minimum(rho[keep], nodes[-1])
    k = np.clip(np.searchsorted(nodes, rho), 1, len(nodes) - 1)
    rise = (rho - nodes[k - 1]) / (nodes[k] - nodes[k - 1])
    local = (np.bincount(k - 1, weights=(1.0 - rise) * values[keep], minlength=len(nodes))
             + np.bincount(k, weights=rise * values[keep], minlength=len(nodes)))
    return comm.allreduce(local, op=MPI.SUM)


def ring_pressure(model, nodes):
    """
    Contact pressure averaged over rings: the hat functions N_k(r) of the
    nodes (ring_nodes) weight the nodal contact forces f_i = int p phi_i ds and
    nodal areas a_i = int phi_i ds of the surface z-dofs,
        p_k = sum_i N_k(r_i) f_i / sum_i N_k(r_i) a_i.
    The pointwise pressure kappa <u_z - g>_+ jumps between neighbouring cells
    because kappa = kappa0 E / h does, while the penetration is continuous.
    By the discrete equilibrium the nodal contact forces are the elastic
    reactions, which do not jump. Returns the ring averages and the sector's
    ring areas sum_i N_k(r_i) a_i, on every rank.
    """
    comm = model.domain.comm
    nodes = np.asarray(nodes, dtype=float)
    forces = model.contact_forces
    with forces.localForm() as loc:
        loc.set(0.0)
    assemble_vector(forces, model.contact_force_form)
    forces.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    force = hat_sums(model.ring_rho, forces.array_r[model.ring_dofs], nodes, comm)
    area = hat_sums(model.ring_rho, model.ring_area, nodes, comm)
    return np.divide(force, area, out=np.zeros_like(force), where=area > 0.0), area


def wedge_pressure(model, nodes, phi, half_width):
    """
    ring_pressure over the wedge of surface within half_width of the azimuth phi:
    a tilted punch's pressure depends on the azimuth, so the full ring would average
    its leading and trailing sides. Returns the averages and the wedge's ring areas.
    """
    comm = model.domain.comm
    nodes = np.asarray(nodes, dtype=float)
    keep = np.abs(np.angle(np.exp(1j * (model.ring_phi - phi)))) <= half_width
    forces = model.contact_forces
    with forces.localForm() as loc:
        loc.set(0.0)
    assemble_vector(forces, model.contact_force_form)
    forces.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    force = hat_sums(model.ring_rho[keep], forces.array_r[model.ring_dofs][keep], nodes, comm)
    area = hat_sums(model.ring_rho[keep], model.ring_area[keep], nodes, comm)
    return np.divide(force, area, out=np.zeros_like(force), where=area > 0.0), area


def _penetration(model, points):
    """u_z - g at surface points, negative where a flat punch's face does not reach."""
    uz = _evaluate(model, model.uh, points)[:, 2] - _evaluate(model, model.rise, points)[:, 2]
    z, r_p = imperfect_surface(model.punch, points[:, 0], points[:, 1], float(model.depth.value),
                               model.rounding, model.tilt)
    delta = uz - z
    return np.where(r_p > B_FLAT, -1.0, delta) if model.punch == "fp" else delta


# Version of contact_edge_search, written with each run. Version 1 (no key in older
# results) refined only the coarse interval past the last point in contact and could miss
# a flank strip past a gap at the corner; version 2 refines from there to r_hi.
EDGE_SEARCH_VERSION = 2


def contact_edge_search(model, thetas, r_lo, r_hi, n_coarse=400, n_fine=41):
    """
    Outermost contact radius along the rays at angles thetas, for an edge whose place
    is not known in advance: the last radius where the penetration changes sign,
    on a coarse grid and then on a fine one from the last coarse point in contact to
    r_hi. The fine pass covers that whole range, not only the next coarse interval:
    at a sharp corner the FE contact set comes in pieces (the face, a gap just inside
    the corner, a strip on the flank), and a strip narrower than the coarse step can
    lie past a coarse point in the gap. NaN on a ray with no contact, as on a tilted
    punch's lifted side, or with contact up to r_hi.
    """
    thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
    coarse = np.linspace(r_lo, r_hi, n_coarse)
    delta = _penetration(model, np.vstack([_surface_points(coarse, t) for t in thetas])).reshape(len(thetas), -1)
    edges = np.full(len(thetas), np.nan)
    for j, d in enumerate(delta):
        inside = np.nonzero(d > 0.0)[0]
        if len(inside) == 0 or inside[-1] == n_coarse - 1:
            continue
        start = inside[-1]
        fine = np.linspace(coarse[start], coarse[-1], (n_coarse - 1 - start) * (n_fine - 1) + 1)
        d_fine = _penetration(model, _surface_points(fine, thetas[j]))
        i = np.nonzero(d_fine > 0.0)[0]
        if len(i) == 0 or i[-1] == len(fine) - 1:
            continue
        i = i[-1]
        edges[j] = fine[i] + (fine[i + 1] - fine[i]) * d_fine[i] / (d_fine[i] - d_fine[i + 1])
    return edges


def contact_edge(model, r, thetas):
    """
    Frustum contact radius along the rays at angles thetas: the last radius
    where the penetration u_z - g changes sign on the ascending radii r,
    interpolated linearly between samples. The penalty pressure is kappa
    times the penetration, so it vanishes there.
    """
    r = np.asarray(r, dtype=float)
    thetas = np.atleast_1d(np.asarray(thetas, dtype=float))
    points = np.vstack([_surface_points(r, theta) for theta in thetas])
    delta = _penetration(model, points).reshape(len(thetas), len(r))
    edges = np.empty(len(thetas))
    for j, d in enumerate(delta):
        penetrating = np.nonzero(d > 0.0)[0]
        if len(penetrating) == 0 or penetrating[-1] == len(r) - 1:
            raise ValueError(f"radii do not bracket the contact edge at {np.degrees(thetas[j]):g} deg")
        i = penetrating[-1]
        edges[j] = r[i] + (r[i + 1] - r[i]) * d[i] / (d[i] - d[i + 1])
    return edges


def export_fields(model, filename):
    """Displacement (interpolated to P1) and von Mises stress (DG0) for ParaView."""
    domain = model.domain
    lmbda = model.E * model.nu / ((1 + model.nu) * (1 - 2 * model.nu))
    mu = model.E / (2 * (1 + model.nu))
    eps = ufl.sym(ufl.grad(model.uh))
    sig = lmbda * ufl.tr(eps) * ufl.Identity(3) + 2.0 * mu * eps
    dev = sig - ufl.tr(sig) / 3.0 * ufl.Identity(3)
    W = fem.functionspace(domain, ("DG", 0))
    von_mises = fem.Function(W, name="von_Mises_stress")
    von_mises.interpolate(fem.Expression(ufl.sqrt(1.5 * ufl.inner(dev, dev)),
                                         W.element.interpolation_points()))
    u1 = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (3,))), name="Displacement")
    u1.interpolate(model.uh)
    with io.XDMFFile(domain.comm, filename, "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(u1)
        xdmf.write_function(von_mises)


def profile_radii(L_factor):
    """
    Sample radii along a surface ray: dense across the punch edge (log-spaced,
    plus every 0.25 nm from 40 nm inside to 60 nm outside it), sparse far out.
    """
    b = B_FLAT
    edge = b * np.concatenate([1 - np.logspace(-1, -5, 25), [1.0], 1 + np.logspace(-5, -1, 25)])
    return np.unique(np.concatenate([np.linspace(0.0, 0.9 * b, 40), edge,
                                     b + 2.5e-4 * np.arange(-160, 241),
                                     np.linspace(1.1 * b, 4.0 * b, 40),
                                     np.geomspace(4.0 * b, 0.8 * L_factor * b, 40)]))


# === Cell 10: Depth Sweep and Save Results ===
def main(argv=None):
    args = parse_args(argv)
    comm = MPI.COMM_WORLD

    def log(*msg):
        if comm.rank == 0:
            print(*msg, flush=True)

    h_min = args.hmin_nm * 1e-3
    D_limit = an.small_strain_depth(B_FLAT)
    if args.depths_nm is None:
        D_limit_nm = np.floor(1e4 * D_limit) / 10.0                  # 842.5 nm, rounded down
        depths_nm = [*np.arange(100.0, D_limit_nm, 100.0), D_limit_nm]
    else:
        depths_nm = [float(s) for s in args.depths_nm.split(",")]
    depths = np.array(sorted(set(depths_nm))) * 1e-3
    export_nm = 1e3 * depths[-1] if args.export_depth_nm is None else args.export_depth_nm
    punches = [p.strip() for p in args.punches.split(",") if p.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    log(f"DOLFINx {dolfinx.__version__}, {comm.size} MPI process(es)")
    log("Geometry parameters:")
    log(f"  Punch: rigid, flat-tip radius b = {B_FLAT} um, half-angle {HALF_ANGLE_DEG} deg")
    log(f"  Substrate: {SECTOR_DEG:.0f}-deg sector, R = H = {args.L_factor:g} b = {args.L_factor*B_FLAT:.1f} um")
    log(f"  Steel: E = {E_SUBSTRATE/1e3:.0f} GPa, nu = {NU_SUBSTRATE}, E* = {E_STAR/1e3:.2f} GPa")
    band = 1e-3 * args.band_nm
    log(f"  Mesh: h = {args.hmin_nm:g} nm + {args.growth} x distance from the edge ring"
        + (f" and the {args.band_nm:g} nm flank band" if band > 0 else "") + f", P{args.degree}")
    log(f"  Contact: penalty kappa0 = {args.kappa0:g}; depths {', '.join(f'{1e3*d:g}' for d in depths)} nm")
    log(f"  Small strain: mean contact strain p_m/E* <= {100*an.SMALL_STRAIN_LIMIT:g} % "
        f"up to D = {1e3*D_limit:.1f} nm")

    t0 = time.perf_counter()
    domain, _, facet_tags = build_mesh(args.L_factor, h_min, args.growth, comm,
                                       h_max_factor=args.hmax_factor, algo3d=args.mesh_algo3d, band=band)
    t_mesh = time.perf_counter() - t0
    num_cells = domain.topology.index_map(3).size_global
    log(f"\nMesh: {num_cells} tetrahedra, {domain.topology.index_map(0).size_global} vertices ({t_mesh:.1f} s)")
    counts = facet_counts(facet_tags, comm)
    for tag, n in counts.items():
        assert n > 0, f"no facets with tag {tag}"
    log(f"  Facet tags verified: {counts}")

    results = {}
    num_dofs = None
    fp_solution = None                  # (displacement, depth) to start the frustum from
    r_line = profile_radii(args.L_factor)
    theta_line = np.radians(45.0)
    edge_thetas = np.radians(np.arange(0.5, 90.0, 1.0))        # rays for the frustum's contact edge
    for punch in punches:
        log(f"\n=== {'Flat-ended cone (FEC)' if punch == 'fec' else 'Cylindrical flat punch (FP)'} ===")
        model = setup_model(domain, facet_tags, punch, degree=args.degree,
                            kappa0=args.kappa0, solver=args.solver)
        num_dofs = model.V.dofmap.index_map.size_global * model.V.dofmap.index_map_bs
        log(f"  DOFs: {num_dofs}")
        if punch == "fec" and fp_solution is not None:
            start_from(model, *fp_solution)
            log("  First depth starts from the flat punch's solution")
        rows = []
        for D in depths:
            t_solve = time.perf_counter()
            res = solve_depth(model, D)
            t_solve = time.perf_counter() - t_solve
            ref = an.solution_at_depth(D, B_FLAT, ALPHA, E_SUBSTRATE, NU_SUBSTRATE)
            F_ref = ref["F"] if punch == "fec" else ref["F_fp"]
            a_ref = ref["a"] if punch == "fec" else B_FLAT
            row = {
                "D_um": float(D),
                "mean_strain": float((ref["p_mean"] if punch == "fec" else ref["p_mean_fp"]) / E_STAR),
                "F_fem_uN": float(res["F"]),
                "F_bottom_uN": float(res["F_bottom"]),
                "force_balance_rel": float(res["F_bottom"] / res["F"] - 1.0),
                "F_analytical_uN": float(F_ref),
                "F_error_rel": float(res["F"] / F_ref - 1.0),
                "contact_radius_um": res["contact_radius"],
                "contact_radius_analytical_um": float(a_ref),
                "contact_area_change_rel": float(res["contact_area"] / (np.pi * B_FLAT**2) - 1.0),
                "max_penetration_um": float(res["max_penetration"]),
                "newton_iterations": int(res["newton_iterations"]),
                "solve_time_s": float(t_solve),
            }
            # Past the handbook contact edge by four elements: the ring averages
            # and the edge search cover every surface node that carries load.
            # The search starts five edge elements inside the flat face, past
            # the rim where the P2 surface can lose contact on coarse meshes.
            r_far = a_ref + 4.0 * (h_min + args.growth * (a_ref - B_FLAT))
            extra = {}
            if punch == "fec":
                try:
                    edges = contact_edge(model, np.arange(B_FLAT - 5.0 * h_min, r_far, 0.01 * h_min), edge_thetas)
                except ValueError as err:                 # keep the sweep; the row shows NaN
                    log(f"    WARNING: contact edge not measured: {err}")
                    edges = np.full(len(edge_thetas), np.nan)
                row.update({"contact_edge_um": float(edges.mean()), "contact_edge_sd_um": float(edges.std()),
                            "contact_edge_min_um": float(edges.min()), "contact_edge_max_um": float(edges.max())})
                extra = {"edge_theta_rad": edge_thetas, "edge_um": edges}
            rows.append(row)
            log(f"  D = {1e3*D:6g} nm: F = {res['F']/1e3:10.4f} mN ({100*row['F_error_rel']:+.3f}% vs handbook), "
                f"a = {res['contact_radius']:.5f} um (handbook {a_ref:.5f}), "
                f"{res['newton_iterations']} Newton its, balance {row['force_balance_rel']:+.1e}")
            if punch == "fec":
                log(f"    contact edge on {len(edge_thetas)} rays: a - b = {1e3*(row['contact_edge_um']-B_FLAT):.3f} nm "
                    f"(sd {1e3*row['contact_edge_sd_um']:.3f}; handbook {1e3*(a_ref-B_FLAT):.3f})")

            w = surface_displacement(model, r_line, theta_line)
            p = contact_pressure(model, r_line, theta_line)
            nodes = ring_nodes(h_min, args.growth, r_out=B_FLAT if punch == "fp" else max(B_FLAT + 0.05, r_far),
                               band=band)
            p_ring, ring_area = ring_pressure(model, nodes)
            if comm.rank == 0:
                if punch == "fec":
                    w_ref = an.surface_displacement(r_line, ref["a"], B_FLAT, ALPHA)
                    p_hb = lambda r: an.pressure(r, ref["a"], B_FLAT, ALPHA, E_STAR)
                else:
                    w_ref = an.fp_surface_displacement(r_line, D, B_FLAT)
                    p_hb = lambda r: an.fp_pressure(r, D, B_FLAT, E_STAR)
                np.savez_compressed(os.path.join(args.out_dir, f"profile_{punch}_D{1e3*D:g}nm.npz"),
                                    r_um=r_line, theta_rad=theta_line, w_um=w, p_MPa=p,
                                    w_handbook_um=w_ref, p_handbook_MPa=p_hb(r_line), D_um=D,
                                    rho_ring_um=nodes, p_ring_MPa=p_ring, ring_area_um2=ring_area,
                                    p_ring_handbook_MPa=an.ring_average(p_hb, nodes), **extra)
            if export_nm > 0 and np.isclose(1e3 * D, export_nm):
                export_fields(model, os.path.join(args.out_dir, f"fields_{punch}_D{1e3*D:g}nm.xdmf"))
        results[punch] = rows
        if punch == "fp":
            fp_solution = (model.uh, float(model.depth.value))

    if comm.rank == 0:
        summary = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model": "rigid punch, frictionless non-bonded contact, penalty + semismooth Newton",
            "geometry": {"b_um": B_FLAT, "half_angle_deg": HALF_ANGLE_DEG, "sector_deg": SECTOR_DEG,
                         "L_factor": args.L_factor, "R_um": args.L_factor * B_FLAT,
                         "H_um": args.L_factor * B_FLAT},
            "material": {"E_MPa": E_SUBSTRATE, "nu": NU_SUBSTRATE, "E_star_MPa": E_STAR},
            "small_strain": {"measure": "mean contact strain p_m / E*",
                             "limit": an.SMALL_STRAIN_LIMIT, "D_limit_um": float(D_limit)},
            "boundary_conditions": {"bottom": "fixed", "side": "traction-free",
                                    "symmetry": "u_x = 0 on x = 0, u_y = 0 on y = 0",
                                    "top": "frictionless unilateral contact u_z <= g(r)"},
            "mesh": {"element": f"P{args.degree} tetrahedron", "cells": int(num_cells),
                     "dofs": int(num_dofs), "h_min_um": h_min, "growth": args.growth, "band_um": band,
                     "h_max_um": args.hmax_factor * args.L_factor * B_FLAT, "mesh_time_s": t_mesh},
            "contact": {"method": "penalty", "kappa0": args.kappa0},
            "solver": {"linear": args.solver, "mpi_ranks": comm.size},
            "results": results,
        }
        with open(os.path.join(args.out_dir, "simulation_parameters.json"), "w") as f:
            json.dump(summary, f, indent=2)
        lines = ["punch,D_nm,mean_strain_pct,F_fem_mN,F_handbook_mN,F_error_pct,a_fem_um,a_handbook_um,"
                 "max_penetration_nm,newton_its,a_edge_um"]
        for punch, rows in results.items():
            for row in rows:
                a_edge = f"{row['contact_edge_um']:.6f}" if "contact_edge_um" in row else ""
                lines.append(f"{punch},{1e3*row['D_um']:g},{100*row['mean_strain']:.4f},{row['F_fem_uN']/1e3:.8g},"
                             f"{row['F_analytical_uN']/1e3:.8g},{100*row['F_error_rel']:.5f},"
                             f"{row['contact_radius_um']:.6f},{row['contact_radius_analytical_um']:.6f},"
                             f"{1e3*row['max_penetration_um']:.4g},{row['newton_iterations']},{a_edge}")
        with open(os.path.join(args.out_dir, "load_depth.csv"), "w") as f:
            f.write("\n".join(lines) + "\n")
        if "fp" in results and "fec" in results:
            log(f"\n  {'D (nm)':>7} {'FEC/FP-1 FEM %':>15} {'handbook %':>11}")
            for rf, rc in zip(results["fp"], results["fec"]):
                log(f"  {1e3*rf['D_um']:7g} {100*(rc['F_fem_uN']/rf['F_fem_uN']-1):15.4f} "
                    f"{100*(rc['F_analytical_uN']/rf['F_analytical_uN']-1):11.4f}")
        log(f"\n✓ Results saved to {os.path.abspath(args.out_dir)}/")


if __name__ == "__main__":
    main()
