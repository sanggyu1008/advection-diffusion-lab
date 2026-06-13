"""이류-확산 결합 솔버 검증 (연산자 분리의 극한 케이스)."""

from __future__ import annotations

import numpy as np

from advection_diffusion.analytic.solutions import gaussian_bump
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.advection import advect_1d
from advection_diffusion.schemes.diffusion import integrate_diffusion_1d
from advection_diffusion.solvers.solver1d import integrate_advection_diffusion_1d


def test_pure_advection_matches_advect():
    """d=0 이면 순수 이류(advect_1d)와 같아야 한다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    a = integrate_advection_diffusion_1d(c0, C=0.4, d=0.0, nsteps=100, scheme="upwind")
    b = advect_1d(c0, C=0.4, nsteps=100, scheme="upwind")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_pure_diffusion_matches_diffuse():
    """C=0 이면 순수 확산과 같아야 한다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    a = integrate_advection_diffusion_1d(c0, C=0.0, d=0.3, nsteps=100, scheme="upwind")
    b = integrate_diffusion_1d(c0, d=0.3, nsteps=100, bc="periodic")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_mass_conservation_periodic():
    """이류+확산 결합도 주기경계에서 질량을 보존한다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    m0 = np.sum(c0)
    out = integrate_advection_diffusion_1d(
        c0, C=0.4, d=0.3, nsteps=150, scheme="lax_wendroff", bc="periodic"
    )
    assert np.isclose(np.sum(out), m0, rtol=1e-10)


def test_store_all_shape():
    g = Grid1D(0.0, 1.0, 50)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    hist = integrate_advection_diffusion_1d(
        c0, C=0.3, d=0.2, nsteps=10, store_all=True
    )
    assert hist.shape == (11, 50)
    np.testing.assert_allclose(hist[0], c0)
