"""
The preliminary log reader (scripts/imperfect_progress.py) on a composite log laid out like Koa's:
a composite run with --sharp-baseline also solves an aligned sharp FP, whose reference moment is
zero, so its rows are not tilted rows and must not be read at the run's tilt.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import imperfect_progress as ip  # noqa: E402

COMPOSITE = """\
[task 12] composite_0.27deg_r100_h16 on cn-08-30-01, 10 ranks, restart 1: --tilt-deg 0.27 --rounding-nm 100 --hmin-nm 16 --band-nm 60 --depths-nm=25.3 --sharp-baseline
Rounding 100 nm, tilt 0.27 deg, 180-deg sector, depths 25.3 nm
=== fp (rounding 100 nm, tilt 0.27 deg) ===
  D =   25.30 nm (h =   75.38): F =   157.1082 mN (ref   116.7628), M =   1074.724 mN um (ref   1683.553), area/pi b^2 = 0.42554, edge -93.72 nm, 44 Newton its, balance +6.2e-14, 847 s
=== fp_sharp (rounding 0 nm, tilt 0 deg) ===
  D =   25.30 nm (h =   25.30): F =   118.8781 mN (ref   117.8031), M =     -0.007 mN um (ref      0.000), area/pi b^2 = 0.99898, edge -0.39 nm, 6 Newton its, balance +1.1e-14, 81 s
"""


@pytest.fixture
def logs(tmp_path):
    (tmp_path / "sfff-imp_15343187_12.out").write_text(COMPOSITE)
    return tmp_path


def test_the_aligned_sharp_baseline_of_a_composite_run_is_not_read_as_tilted(logs):
    rows = list(ip.logged_depths(logs))
    assert [r["punch"] for r in rows] == ["fp"]
    assert rows[0]["theta_deg"] == 0.27
    assert rows[0]["M_ratio"] == pytest.approx(1074.724 / 1683.553)
