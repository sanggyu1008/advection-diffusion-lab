"""암시적/Crank–Nicolson 확산(θ-방법) 검증."""

from __future__ import annotations

import numpy as np
import pytest

from advection_diffusion.analytic.solutions import diffusion_gaussian, gaussian_bump
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.diffusion import (
    integrate_diffusion_1d,
    integrate_diffusion_theta_1d,
    laplacian_matrix_1d,
)
from advection_diffusion.boundaries.boundaries import laplacian_1d


def _weighted_variance(x, c):
    w = c / np.sum(c)
    mean = np.sum(w * x)
    return np.sum(w * (x - mean) ** 2)


def test_laplacian_matrix_matches_stencil():
    """laplacian_matrix_1d @ c == laplacian_1d(c) (periodic/neumann)."""
    rng = np.random.default_rng(1)
    c = rng.standard_normal(30)
    for bc in ("periodic", "neumann"):
        L = laplacian_matrix_1d(30, bc)
        np.testing.assert_allclose(L @ c, laplacian_1d(c, bc), atol=1e-12)


def test_laplacian_matrix_dirichlet_raises():
    with pytest.raises(ValueError):
        laplacian_matrix_1d(10, "dirichlet")


def test_theta_zero_matches_explicit():
    """theta=0 은 explicit FTCS 와 동일해야 한다."""
    g = Grid1D(0.0, 1.0, 100)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    a = integrate_diffusion_theta_1d(c0, d=0.4, nsteps=50, theta=0.0, bc="periodic")
    b = integrate_diffusion_1d(c0, d=0.4, nsteps=50, bc="periodic")
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_implicit_stable_at_large_d():
    """implicit/CN 은 d > 1/2 (explicit 불안정 영역)에서도 안정하다."""
    nx = 100
    c0 = np.where(np.arange(nx) % 2 == 0, 1.0, -1.0)  # checkerboard
    for theta in (0.5, 1.0):
        out = integrate_diffusion_theta_1d(
            c0, d=5.0, nsteps=50, theta=theta, bc="periodic"
        )
        assert np.max(np.abs(out)) <= np.max(np.abs(c0)) + 1e-9


def test_implicit_mass_conservation():
    """periodic/neumann 에서 θ-방법도 총 질량을 보존한다."""
    g = Grid1D(0.0, 2.0, 200)
    c0 = gaussian_bump(g.x, center=1.0, width=0.1)
    m0 = np.sum(c0)
    for bc in ("periodic", "neumann"):
        for theta in (0.5, 1.0):
            out = integrate_diffusion_theta_1d(
                c0, d=2.0, nsteps=80, theta=theta, bc=bc
            )
            assert np.isclose(np.sum(out), m0, rtol=1e-9)


def test_crank_nicolson_matches_gaussian():
    """Crank–Nicolson 수치해가 가우시안 정확해와 거의 일치한다."""
    g = Grid1D(0.0, 2.0, 400)
    sigma0, K = 0.08, 0.01
    d = 0.4
    dt = d * g.dx**2 / K
    nsteps = 400
    t = nsteps * dt

    mass = np.sqrt(2.0 * np.pi) * sigma0
    c0 = gaussian_bump(g.x, center=1.0, width=sigma0)
    out = integrate_diffusion_theta_1d(c0, d=d, nsteps=nsteps, theta=0.5, bc="periodic")
    exact = diffusion_gaussian(g.x, t=t, K=K, center=1.0, sigma0=sigma0, mass=mass)
    assert np.max(np.abs(out - exact)) < 0.02 * np.max(c0)


def test_implicit_variance_growth():
    """implicit 가우시안 확산도 sigma^2 = sigma0^2 + 2Kt 를 따른다."""
    g = Grid1D(0.0, 2.0, 400)
    sigma0, K = 0.08, 0.01
    d = 2.0  # explicit 라면 불안정한 큰 값
    dt = d * g.dx**2 / K
    nsteps = 60
    t = nsteps * dt
    c0 = gaussian_bump(g.x, center=1.0, width=sigma0)
    out = integrate_diffusion_theta_1d(c0, d=d, nsteps=nsteps, theta=1.0, bc="periodic")
    var_num = _weighted_variance(g.x, out)
    assert np.isclose(var_num, sigma0**2 + 2.0 * K * t, rtol=0.03)
