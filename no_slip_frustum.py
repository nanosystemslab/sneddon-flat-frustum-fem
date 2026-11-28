"""
Rigid frustum with no slip on an elastic half-space (handbook Sect. 2.6.1 method,
Popov, Hess & Willert 2019): A = a / b at xi = D tan(alpha) / b from
    A - 1 = int_0^xi [1 - f(A(xi) / A(xi'))] dxi',
f the no-slip flat-punch surface displacement (Eq. 2.143). F_FEC / F_FP is the mean of A.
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
    """1 - f(x) in a form without cancellation near the edge (s = sech v, d2 = x^2 - 1)."""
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
    """Geometric xi grid ending at xi_max (start 1e-2, n = 1200 is converged to ~1 % in area excess)."""
    return np.geomspace(start, xi_max, n)


def radius_ratio(xis, nu):
    """
    A = a / b on the grid xis. Takes the largest root by scanning, since the
    bonded-edge oscillation can give several roots near the previous radius.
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
