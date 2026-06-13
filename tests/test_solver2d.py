"""2차원 이류-확산 솔버 (차원 분리 donor-cell) 검증."""

from __future__ import annotations

import numpy as np

from advection_diffusion.grids.grid2d import Grid2D
from advection_diffusion.solvers.solver2d import (
    integrate_advection_diffusion_2d,
    laplacian_2d,
)
from advection_diffusion.velocity.fields import (
    double_gyre,
    solid_body_rotation,
    uniform,
)


def _gauss2d(g, xc, yc, sigma=0.08):
    return np.exp(-((g.X - xc) ** 2 + (g.Y - yc) ** 2) / (2.0 * sigma**2))


def test_laplacian_2d_constant_zero():
    c = np.full((20, 30), 4.0)
    for bc in ("periodic", "neumann"):
        np.testing.assert_allclose(laplacian_2d(c, 0.1, 0.1, bc), 0.0, atol=1e-12)


def test_laplacian_2d_separable():
    """알려진 함수의 Laplacian 과 비교 (주기)."""
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=64, ny=64, periodic=True)
    c = np.sin(2 * np.pi * g.X) * np.sin(2 * np.pi * g.Y)
    lap = laplacian_2d(c, g.dx, g.dy, "periodic")
    exact = -2.0 * (2 * np.pi) ** 2 * c
    assert np.max(np.abs(lap - exact)) < 0.1 * np.max(np.abs(exact))


def test_uniform_advection_mass_conservation_periodic():
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=50, ny=50, periodic=True)
    c0 = _gauss2d(g, 0.5, 0.5)
    m0 = g.integral(c0)
    vfn = lambda X, Y, t: uniform(X, Y, t, u0=1.0, v0=0.5)
    dt = 0.4 * g.dx / 1.0
    out = integrate_advection_diffusion_2d(c0, g, vfn, dt=dt, nsteps=100)
    assert np.isclose(g.integral(out), m0, rtol=1e-10)


def test_uniform_advection_translates_peak():
    """균일 흐름은 봉우리를 (u t, v t) 만큼 평행이동시킨다 (주기)."""
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=80, ny=80, periodic=True)
    c0 = _gauss2d(g, 0.25, 0.25, sigma=0.07)
    u0, v0 = 1.0, 0.0
    dt = 1.0 * g.dx / u0  # C_x = 1 정확이류
    nsteps = 20
    vfn = lambda X, Y, t: uniform(X, Y, t, u0=u0, v0=v0)
    out = integrate_advection_diffusion_2d(c0, g, vfn, dt=dt, nsteps=nsteps)
    # 예상 중심 x = 0.25 + u*nsteps*dt
    shift = u0 * nsteps * dt
    jpeak, ipeak = np.unravel_index(np.argmax(out), out.shape)
    assert np.isclose(g.x[ipeak] % 1.0, (0.25 + shift) % 1.0, atol=2 * g.dx)
    assert np.isclose(g.y[jpeak], 0.25, atol=2 * g.dy)


def test_rotation_mass_conservation():
    """회전장(닫힌 도메인)에서 총 질량 보존."""
    g = Grid2D(-1.0, 1.0, -1.0, 1.0, nx=60, ny=60, periodic=False)
    c0 = _gauss2d(g, 0.4, 0.0, sigma=0.12)
    m0 = g.integral(c0)
    vfn = lambda X, Y, t: solid_body_rotation(X, Y, t, omega=1.0, xc=0.0, yc=0.0)
    dt = 0.3 * g.dx / 1.0  # |u|_max ~ omega*R
    out = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=dt, nsteps=200, closed=True
    )
    assert np.isclose(g.integral(out), m0, rtol=1e-9)


def test_rotation_returns_after_full_turn():
    """한 바퀴(2π/ω) 회전 후 봉우리가 시작 위치 근처로 돌아온다."""
    g = Grid2D(-1.0, 1.0, -1.0, 1.0, nx=120, ny=120, periodic=False)
    xc0, yc0 = 0.4, 0.0
    c0 = _gauss2d(g, xc0, yc0, sigma=0.12)
    omega = 1.0
    period = 2.0 * np.pi / omega
    dt = 0.2 * g.dx
    nsteps = int(round(period / dt))
    vfn = lambda X, Y, t: solid_body_rotation(X, Y, t, omega=omega, xc=0.0, yc=0.0)
    out = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=dt, nsteps=nsteps, closed=True
    )
    jpeak, ipeak = np.unravel_index(np.argmax(out), out.shape)
    # 수치확산으로 약해지지만 위치는 시작점 근처
    assert np.hypot(g.x[ipeak] - xc0, g.y[jpeak] - yc0) < 0.15


def test_pure_diffusion_2d_spreads():
    """순수 확산이 봉우리를 낮추고 넓힌다 (질량 보존)."""
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=60, ny=60, periodic=True)
    c0 = _gauss2d(g, 0.5, 0.5, sigma=0.07)
    m0 = g.integral(c0)
    vfn = lambda X, Y, t: uniform(X, Y, t, u0=0.0, v0=0.0)
    K = 0.005
    dt = 0.2 * g.dx**2 / K  # d=0.2 < 0.25 (2D 안정한계)
    out = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=dt, nsteps=100, K=K, bc_diffuse="periodic"
    )
    assert np.max(out) < np.max(c0)
    assert np.isclose(g.integral(out), m0, rtol=1e-9)


def test_double_gyre_mass_conservation_closed():
    """double-gyre 닫힌 도메인에서 총 질량 보존."""
    (x0, x1), (y0, y1) = (0.0, 2.0), (0.0, 1.0)
    g = Grid2D(x0, x1, y0, y1, nx=80, ny=40, periodic=False)
    c0 = _gauss2d(g, 0.5, 0.5, sigma=0.12)
    m0 = g.integral(c0)
    vfn = lambda X, Y, t: double_gyre(X, Y, t, A=0.1, epsilon=0.25)
    dt = 0.1
    out = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=dt, nsteps=100, closed=True
    )
    assert np.isclose(g.integral(out), m0, rtol=1e-9)


def test_strang_runs_and_conserves():
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=50, ny=50, periodic=True)
    c0 = _gauss2d(g, 0.5, 0.5)
    m0 = g.integral(c0)
    vfn = lambda X, Y, t: uniform(X, Y, t, u0=1.0, v0=0.7)
    dt = 0.3 * g.dx
    out = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=dt, nsteps=50, strang=True
    )
    assert np.isclose(g.integral(out), m0, rtol=1e-10)


def test_store_every_shape():
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=20, ny=20, periodic=True)
    c0 = _gauss2d(g, 0.5, 0.5)
    vfn = lambda X, Y, t: uniform(X, Y, t, u0=1.0, v0=0.0)
    frames = integrate_advection_diffusion_2d(
        c0, g, vfn, dt=0.3 * g.dx, nsteps=20, store_every=5
    )
    assert frames.shape == (5, 20, 20)  # 초기 + 4 스냅샷
    np.testing.assert_allclose(frames[0], c0)
