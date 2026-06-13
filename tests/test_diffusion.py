"""1차원 확산 스킴 검증 (보존, 안정성, 가우시안 정확해)."""

from __future__ import annotations

import numpy as np

from advection_diffusion.analytic.solutions import diffusion_gaussian, gaussian_bump
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.diffusion import (
    integrate_diffusion_1d,
    step_diffusion_ftcs,
)


def _weighted_variance(x, c):
    w = c / np.sum(c)
    mean = np.sum(w * x)
    return np.sum(w * (x - mean) ** 2)


def test_constant_field_unchanged():
    """상수 장은 확산으로 변하지 않는다 (Laplacian = 0)."""
    c0 = np.full(100, 2.5)
    for bc in ("periodic", "neumann"):
        out = step_diffusion_ftcs(c0, d=0.4, bc=bc)
        np.testing.assert_allclose(out, c0, atol=1e-12)


def test_mass_conservation_periodic_and_neumann():
    """주기/Neumann 경계에서 확산은 총 질량을 보존한다."""
    g = Grid1D(0.0, 2.0, 400)
    c0 = gaussian_bump(g.x, center=1.0, width=0.08)
    m0 = np.sum(c0)
    for bc in ("periodic", "neumann"):
        out = integrate_diffusion_1d(c0, d=0.4, nsteps=200, bc=bc)
        assert np.isclose(np.sum(out), m0, rtol=1e-10)


def test_gaussian_variance_growth():
    """가우시안 확산: sigma^2(t) = sigma0^2 + 2 K t 를 수치적으로 검증."""
    g = Grid1D(0.0, 2.0, 400)  # dx = 0.005
    sigma0 = 0.08
    K = 0.01
    d = 0.4
    dt = d * g.dx**2 / K
    nsteps = 500
    t = nsteps * dt

    c0 = gaussian_bump(g.x, center=1.0, width=sigma0)
    out = integrate_diffusion_1d(c0, d=d, nsteps=nsteps, bc="periodic")

    var_num = _weighted_variance(g.x, out)
    var_exact = sigma0**2 + 2.0 * K * t
    assert np.isclose(var_num, var_exact, rtol=0.02)


def test_matches_analytic_gaussian():
    """수치해가 가우시안 정확해와 거의 일치한다."""
    g = Grid1D(0.0, 2.0, 400)
    sigma0 = 0.08
    K = 0.01
    d = 0.4
    dt = d * g.dx**2 / K
    nsteps = 400
    t = nsteps * dt

    # 질량 = ∫ gaussian_bump dx = amplitude * sqrt(2 pi) * sigma0
    mass = np.sqrt(2.0 * np.pi) * sigma0
    c0 = gaussian_bump(g.x, center=1.0, width=sigma0)
    out = integrate_diffusion_1d(c0, d=d, nsteps=nsteps, bc="periodic")
    exact = diffusion_gaussian(g.x, t=t, K=K, center=1.0, sigma0=sigma0, mass=mass)

    assert np.max(np.abs(out - exact)) < 0.02 * np.max(c0)


def test_ftcs_unstable_above_half():
    """d > 1/2 이면 가장 짧은 파장(checkerboard) 모드가 폭발한다."""
    nx = 100
    c0 = np.where(np.arange(nx) % 2 == 0, 1.0, -1.0)  # 최단파장 모드
    out = integrate_diffusion_1d(c0, d=0.6, nsteps=50, bc="periodic")
    assert np.max(np.abs(out)) > 10.0 * np.max(np.abs(c0))


def test_ftcs_stable_at_half():
    """d <= 1/2 이면 진폭이 커지지 않는다 (감쇠)."""
    nx = 100
    c0 = np.where(np.arange(nx) % 2 == 0, 1.0, -1.0)
    out = integrate_diffusion_1d(c0, d=0.5, nsteps=50, bc="periodic")
    assert np.max(np.abs(out)) <= np.max(np.abs(c0)) + 1e-12
