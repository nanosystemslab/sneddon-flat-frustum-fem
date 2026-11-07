"""
The mesh-slice figures (scripts/figures/plot_mesh_slices.py) on a synthetic face: the first window
is the whole substrate, and the fine elements along the flank are the strip, as in the captions.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "figures"))
import plot_mesh_slices as pms  # noqa: E402


@pytest.fixture(scope="module")
def faces():
    """A fan of triangles from the axis out past the corner, in (x, z) um, for every mesh."""
    b, L = pms.fc.B_FLAT, pms.L_FACTOR * pms.fc.B_FLAT
    x = np.concatenate([np.linspace(0.0, b - 0.05, 8), b + 1e-3 * np.linspace(-40.0, 40.0, 9), [2 * b, L]])
    tri = [[(x0, 0.0), (x1, 0.0), (x0, -(x1 - x0))] for x0, x1 in zip(x[:-1], x[1:])]
    poly = np.array(tri)
    return {name: (poly, 1000, float(h), float(band)) for name, h, band in pms.MESHES}


def all_text(fig):
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts]
    return out


def test_the_zoom_starts_from_the_whole_substrate_and_names_the_flank_strip(faces):
    fig = pms.zoom_sequence(faces, pms.get_colors(4))
    L = pms.L_FACTOR * pms.fc.B_FLAT
    assert fig.axes[0].get_title() == rf"whole substrate, {L:.0f} $\mu$m"
    text = all_text(fig)
    assert any(t.startswith("12 nm strip of fine elements") for t in text)
    assert not any("band" in t or "whole face" in t for t in text)
    plt.close(fig)


def test_the_edge_closeups_name_the_flank_strip(faces):
    fig = pms.edge_closeups(faces, pms.get_colors(4))
    ylabels = [ax.get_ylabel().split("\n")[0] for ax in fig.axes if ax.get_ylabel()]
    assert ylabels == ["no strip", "12 nm strip of fine elements"]
    assert not any("band" in t for t in all_text(fig))
    plt.close(fig)
