"""
Which tilted runs the tilt figure uses for the frustum's contact edge: h_min <= 8 nm
(the ~11 nm flank strip is unresolved at 16 nm) and edge search version 2 only.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "figures"))
import plot_imperfections as pim  # noqa: E402


def _run(root, name, finished=True, profile=True, edge_search=2):
    path = root / name
    path.mkdir(parents=True)
    if finished:
        summary = {"results": {}} if edge_search is None else {"results": {}, "edge_search": edge_search}
        (path / "simulation_parameters.json").write_text(json.dumps(summary))
    if profile:
        (path / "profile_fec_D842.5nm.npz").write_bytes(b"")


def test_edge_runs_take_the_finest_finished_run_at_or_below_the_limit(tmp_path):
    _run(tmp_path, "tilt_1deg_h16")
    _run(tmp_path, "tilt_1deg_h8")
    _run(tmp_path, "tilt_1deg_h4")
    _run(tmp_path, "tilt_2deg_h16")
    _run(tmp_path, "tilt_2deg_h8", finished=False)
    _run(tmp_path, "tilt_3deg_h8", profile=False)
    _run(tmp_path, "tilt_0deg_h4")
    _run(tmp_path, "tilt_1deg_h16_g0.15")
    assert pim.edge_runs(tmp_path, max_h_nm=8) == {1.0: "tilt_1deg_h4"}


def test_no_edge_runs_while_only_coarse_meshes_have_finished(tmp_path):
    _run(tmp_path, "tilt_0.27deg_h16")
    assert pim.edge_runs(tmp_path, max_h_nm=8) == {}


def test_runs_from_the_old_edge_search_are_left_out(tmp_path):
    _run(tmp_path, "tilt_1deg_h4", edge_search=None)
    _run(tmp_path, "tilt_1deg_h8")
    _run(tmp_path, "tilt_0.27deg_h8", edge_search=1)
    assert pim.edge_runs(tmp_path, max_h_nm=8) == {1.0: "tilt_1deg_h8"}


def test_edge_runs_take_a_frustum_only_rerun_from_its_edge_folder(tmp_path):
    """tilt_*_edge supplies the frustum's rings; the old run's loads and areas stay in use."""
    _run(tmp_path, "tilt_1deg_h4", edge_search=None)
    _run(tmp_path, "tilt_1deg_h4_edge")
    _run(tmp_path, "tilt_0deg_h4_edge")
    _run(tmp_path, "tilt_1deg_h8")
    _run(tmp_path, "tilt_0.27deg_h8")
    assert pim.edge_runs(tmp_path, max_h_nm=8) == {0.27: "tilt_0.27deg_h8", 1.0: "tilt_1deg_h4_edge"}


def test_edge_curves_are_labelled_by_tilt_and_mesh_size():
    assert pim.edge_label(0.27, "tilt_0.27deg_h8") == r"$0.27^\circ$, 8 nm"
    assert pim.edge_label(1.0, "tilt_1deg_h4_edge") == r"$1^\circ$, 4 nm"


def test_each_edge_run_has_the_aligned_ring_of_its_own_mesh_as_reference(tmp_path):
    """Panel (c) uses the aligned ring on the same mesh, never from edge search version 1."""
    _run(tmp_path, "tilt_0deg_h4_edge")
    _run(tmp_path, "tilt_0deg_h8")
    _run(tmp_path, "tilt_0deg_h4", edge_search=None)
    assert pim.aligned_edge_run("tilt_1deg_h4_edge", tmp_path) == "tilt_0deg_h4_edge"
    assert pim.aligned_edge_run("tilt_0.27deg_h8", tmp_path) == "tilt_0deg_h8"
    assert pim.aligned_edge_run("tilt_1deg_h4", tmp_path) is None
