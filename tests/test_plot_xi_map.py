"""
The Shore A row of the xi map (plot_xi_map.py) against Briscoe & Sebastian (1993):
shank contact at h1 = 1.7576 mm, hardness 30 (scale 100 at no travel, 0 at 2.5 mm).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "figures"))
import plot_xi_map as xm  # noqa: E402


def test_durometer_reaches_its_shank_at_the_depth_briscoe_and_sebastian_give():
    xi = xm.PUBLISHED["durometer"]
    assert xm.shore_a_depth(xi) == pytest.approx(1.7576, abs=5e-4)
    assert xm.shore_a_hardness(xm.shore_a_depth(xi)) == pytest.approx(30.0, abs=0.5)


def test_shore_a_scale_runs_from_100_at_first_contact_to_0_at_full_travel():
    assert xm.shore_a_hardness(0.0) == pytest.approx(100.0)
    assert xm.shore_a_hardness(2.5) == pytest.approx(0.0)
