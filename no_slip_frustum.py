"""
The rigid frustum with no slip on an elastic half-space, the other limit of the
frictionless solution in frustum_analytical.py.

Handbook Sect. 2.6 (Popov, Hess & Willert 2019) treats the flat punch and the cone
with no slip, not the frustum. Sect. 2.6.1 supplies the method: taking the contact
from a to a + da is an infinitesimal flat punch of radius a. With f(x) the surface
displacement outside a no-slip flat punch per unit depth (Eq. 2.143), the frustum's
contact ratio A = a / b at xi = D tan(alpha) / b follows from

    A - 1 = int_0^xi [1 - f(A(xi) / A(xi'))] dxi'

and, since the stiffness is beta 2 E* a at every depth, F_FEC / F_FP at equal depth is
the mean of A over the depth, the factor beta cancelling exactly.
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(4)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS


def stiffness_ratio(nu):
    """Eq. (2.141): no-slip over frictionless flat-punch stiffness, (1 - nu) ln(3 - 4 nu) / (1 - 2 nu)."""
    if abs(nu - 0.5) < 1e-12:
        return 1.0
    return (1.0 - nu) * np.log(3.0 - 4.0 * nu) / (1.0 - 2.0 * nu)


def _oscillation_index(nu):
    """epsilon = ln(3 - 4 nu) / (2 pi), zero when incompressible."""
    return np.log(3.0 - 4.0 * nu) / (2.0 * np.pi)


def _kernel_exact(x, eps):
    """
    1 - f(x), written so that nothing cancels near the edge. With s = sech(v) and d2 = x^2 - 1,
    1 - f = (2/pi) cosh(pi eps) int_0^inf cos(2 eps v) s d2 / ((w + s) w) dv, w = sqrt(d2 + s^2).
    """
    d2 = (x - 1.0) * (x + 1.0)

    def integrand(v):
        s = 1.0 / np.cosh(v)
        w = np.sqrt(d2 + s * s)
        return np.cos(2.0 * eps * v) * s * d2 / ((w + s) * w)

    vc = max(np.log(2.0 / np.sqrt(d2)), 0.0)    # where s^2 ~ d2, the integrand's feature
    edges = [0.0, vc, vc + 4.0, vc + 45.0] if vc > 0.0 else [0.0, 4.0, 45.0]
    total = sum(quad(integrand, lo, hi, limit=400, epsabs=1e-15, epsrel=1e-12)[0]
                for lo, hi in zip(edges[:-1], edges[1:]))
    return 2.0 / np.pi * np.cosh(np.pi * eps) * total


@lru_cache(maxsize=4)
def _kernel_table(eps):
    """1 - f goes as sqrt(d), d = x - 1, times a slow log-periodic factor, so spline (1 - f)/sqrt(d) in ln d."""
    ds = np.geomspace(1e-11, 1e7, 2600)
    spline = CubicSpline(np.log(ds), np.array([_kernel_exact(1.0 + d, eps) for d in ds]) / np.sqrt(ds))

    def kernel(x):
        """1 - f(x) outside the edge, x > 1, and 0 at and inside it."""
        x = np.asarray(x, dtype=float)
        d = np.maximum(x - 1.0, 1e-11)
        return np.where(x > 1.0, spline(np.log(d)) * np.sqrt(d), 0.0)

    return kernel


def xi_grid(xi_max, n, start=1e-2):
    """
    Geometric grid of xi for the march, ending at xi_max. At the 5 % strain limit (xi = 0.045)
    the defaults of radius_ratio's callers, start 1e-2 and n = 1200, give a - b = 4.17 nm and an
    area excess of 0.078 % (0.0777-0.0790 % over start 1e-3 to 1e-2 and n = 300-1200; the load
    excess, 0.0101 %, does not move).
    """
    return np.geomspace(start, xi_max, n)


def radius_ratio(xis, nu):
    """
    A = a / b on the ascending grid xis, marching with A linear in xi over a step and four
    Gauss points each. The edge is the largest root, the last upward crossing of the residual
    on a scan above the previous radius: outside it the surface must clear the flank. The
    bonded edge's oscillation makes the kernel negative for x - 1 below about 6e-7, so the
    residual can cross zero more than once near the previous radius and a bracketing solver
    alone may stop on a smaller root. Nothing below about 1e-5 b has physical meaning.
    """
    kernel = _kernel_table(_oscillation_index(nu))
    a = np.ones(len(xis))
    dxi = np.diff(xis, prepend=0.0)
    pts = np.ones((len(xis), len(_NODES)))
    for n in range(len(xis)):
        lo_a = a[n - 1] if n > 0 else 1.0
        old = pts[:n]

        def residual(a_n):
            total = np.sum(kernel(a_n / old) * _WEIGHTS * dxi[:n, None]) if n > 0 else 0.0
            cur = lo_a + _NODES * (a_n - lo_a)
            return a_n - 1.0 - total - np.sum(kernel(a_n / cur) * _WEIGHTS) * dxi[n]

        upper = max(lo_a * 1.5, 1.0 + 2.0 * xis[n] + 1e-3)
        trial = lo_a + np.concatenate(([0.0], np.geomspace(1e-12, upper - lo_a, 400)))
        res = np.array([residual(t) for t in trial])
        if res[-1] < 0.0:
            raise ValueError(f"no root below {upper} at xi = {xis[n]}: widen the scan")
        up = np.nonzero((res[:-1] < 0.0) & (res[1:] >= 0.0))[0]
        a_n = (brentq(residual, trial[up[-1]], trial[up[-1] + 1], xtol=1e-15, rtol=1e-14)
               if up.size else lo_a)    # residual >= 0 throughout: the edge does not move
        a[n] = a_n
        pts[n] = lo_a + _NODES * (a_n - lo_a)
    return a


def load_excess(xis, a):
    """F_FEC / F_FP - 1 at equal depth: the mean of A over the depth, less one (A linear over each step)."""
    dxi = np.diff(xis, prepend=0.0)
    a0 = np.concatenate(([1.0], a[:-1]))
    return np.cumsum(0.5 * (a0 + a) * dxi) / xis - 1.0
