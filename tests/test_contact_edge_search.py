"""contact_edge_search on a piecewise-linear penetration field, with a flank strip narrower than the coarse step."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")  # FEM test: needs FEniCSx (README, Dependencies)

import frustum_contact as fc

B = fc.B_FLAT
NM = 1e-3


def _field(monkeypatch, delta_of_r):
    def penetration(model, points):
        return delta_of_r(np.hypot(points[:, 0], points[:, 1]))
    monkeypatch.setattr(fc, "_penetration", penetration)


def _tilted_grid(h_min):
    """imperfect_contact.py's search range for a tilted punch, coarse step ~h_min."""
    band = 0.1
    return 0.0, B + band + 8.0 * h_min, int(min(1500, 2 + B / h_min))


def test_a_contiguous_contact_ends_where_the_penetration_changes_sign(monkeypatch):
    _field(monkeypatch, lambda r: (B + 5.0 * NM) - r)
    r_lo, r_hi, n = _tilted_grid(0.008)
    edges = fc.contact_edge_search(None, np.radians([2.5, 92.5]), r_lo, r_hi, n_coarse=n)
    assert edges == pytest.approx(B + 5.0 * NM, abs=1e-9)


def test_a_flank_strip_past_a_gap_and_narrower_than_the_coarse_step_is_found(monkeypatch):
    # Face contact to b - 0.11 nm, gap, strip b + 5.25..7.5 nm: no coarse point lands in the strip
    face_end, strip = B - 0.11 * NM, (B + 5.25 * NM, B + 7.5 * NM)
    _field(monkeypatch, lambda r: np.where(r < B, face_end - r, np.minimum(r - strip[0], strip[1] - r)))
    r_lo, r_hi, n = _tilted_grid(0.008)
    coarse = np.linspace(r_lo, r_hi, n)
    assert not np.any((coarse > strip[0]) & (coarse < strip[1]))
    edges = fc.contact_edge_search(None, np.radians([177.5]), r_lo, r_hi, n_coarse=n)
    assert edges[0] == pytest.approx(strip[1], abs=1e-9)


def test_the_outermost_of_two_detached_strips_is_the_edge(monkeypatch):
    strips = ((B + 3.0 * NM, B + 4.0 * NM), (B + 12.0 * NM, B + 14.0 * NM))

    def delta(r):
        d = np.where(r < B, (B - 1.0 * NM) - r, -1.0)
        for lo, hi in strips:
            d = np.where((r > lo) & (r < hi), np.minimum(r - lo, hi - r), d)
        return np.where((r >= strips[1][1]), strips[1][1] - r, d)

    _field(monkeypatch, delta)
    r_lo, r_hi, n = _tilted_grid(0.016)
    edges = fc.contact_edge_search(None, np.radians([2.5]), r_lo, r_hi, n_coarse=n)
    assert edges[0] == pytest.approx(strips[1][1], abs=1e-9)


def test_a_ray_with_no_contact_or_contact_to_the_end_of_the_range_gives_nan(monkeypatch):
    r_lo, r_hi, n = _tilted_grid(0.016)
    _field(monkeypatch, lambda r: -np.ones_like(r))
    assert np.isnan(fc.contact_edge_search(None, np.radians([90.0]), r_lo, r_hi, n_coarse=n)[0])
    _field(monkeypatch, lambda r: np.ones_like(r))
    assert np.isnan(fc.contact_edge_search(None, np.radians([90.0]), r_lo, r_hi, n_coarse=n)[0])
