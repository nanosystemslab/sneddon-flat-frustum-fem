"""scripts/figures/plot_convergence.py: the mesh families use the paper's name "strip"."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "figures"))
import plot_convergence as pcv  # noqa: E402


def test_the_mesh_families_are_named_by_the_flank_strip_as_in_the_caption():
    assert [family[0] for family in pcv.FAMILIES] == ["no strip", "12 nm strip of fine elements"]
