"""
The diamond punch's series compliance against its height (punch_height_compliance.py),
on coarse meshes: its load weights from the flat punch's exact pressure, and its limits
from uniaxial compression. The coupled runs give the reference at H = 2 b.
"""

import numpy as np
import pytest

import elastic_punch_contact as ep
import frustum_contact as fc
import punch_height_compliance as ph

B = fc.B_FLAT
E, NU = ep.E_PUNCH, ep.NU_PUNCH


def test_rigid_ring_forces_add_up_to_the_load_on_a_sector():
    nodes = fc.ring_nodes(0.1, 0.6)
    assert ph.rigid_ring_forces(nodes, 1.0).sum() == pytest.approx(0.25, rel=1e-12)


def test_rigid_ring_forces_put_half_the_load_past_the_sqrt3_over_2_radius():
    # p ~ 1 / sqrt(b^2 - r^2): load inside r is 1 - sqrt(1 - r^2/b^2), so half lies outside r = b sqrt(3)/2
    nodes = np.linspace(0.0, B, 2001)
    w = ph.rigid_ring_forces(nodes, 1.0)
    assert 4.0 * w[nodes > B * np.sqrt(3.0) / 2.0].sum() == pytest.approx(0.5, abs=2e-3)


@pytest.mark.parametrize("punch", ["fp", "fec"])
def test_shaft_compliance_is_uniaxial_compression(punch):
    R = B + (2.0 * B * np.tan(fc.ALPHA) if punch == "fec" else 0.0)
    assert ph.shaft_compliance(punch, 2.0, E) == pytest.approx(2.0 * B / (np.pi * E * B * R), rel=1e-14)


@pytest.mark.parametrize("punch,reference", [("fp", 0.053727e-6), ("fec", 0.028635e-6)])
def test_two_b_punch_reproduces_the_coupled_compliance(punch, reference):
    # Coarse mesh; the 4 nm coupled runs give 0.053727 and 0.028635 nm/mN
    res = ph.series_compliance(punch, 2.0, E, NU, h_min=0.1, growth=0.6, h_max_factor=0.1, solver="mumps")
    assert res["C_um_per_uN"] == pytest.approx(reference, rel=0.03)


def test_compliance_splits_into_shaft_and_a_tip_fraction():
    res = ph.series_compliance("fp", 2.0, E, NU, h_min=0.1, growth=0.6, h_max_factor=0.1, solver="mumps")
    tip = 1.0 / (2.0 * B * E / (1.0 - NU**2))
    assert res["C_um_per_uN"] == pytest.approx(res["shaft_um_per_uN"] + res["tip_fraction"] * tip, rel=1e-12)


def test_load_ratio_follows_the_series_compliance():
    k = 2.0 * B * fc.E_STAR
    assert ph.load_ratio(0.053727e-6, k) == pytest.approx(1.0 / (1.0 + 0.053727e-6 * k), rel=1e-14)
