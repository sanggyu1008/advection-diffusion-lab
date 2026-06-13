"""Stage 3: Strang 분리와 정상상태 이류-확산 해석해 검증."""

from __future__ import annotations

import numpy as np

from advection_diffusion.analytic.solutions import (
    gaussian_bump,
    steady_advection_diffusion,
)
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.advection import advect_1d
from advection_diffusion.schemes.diffusion import integrate_diffusion_1d
from advection_diffusion.solvers.solver1d import (
    integrate_advection_diffusion_1d,
    integrate_advection_diffusion_strang_1d,
)


def test_strang_pure_advection():
    """d=0 이면 Strang 분리도 순수 이류와 같다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    a = integrate_advection_diffusion_strang_1d(
        c0, C=0.4, d=0.0, nsteps=100, scheme="lax_wendroff"
    )
    b = advect_1d(c0, C=0.4, nsteps=100, scheme="lax_wendroff")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_strang_pure_diffusion():
    """C=0 이면 Strang 한 스텝은 d/2 확산 두 번이다.

    이류가 없으면 두 반-스텝이 연달아 적용되므로, nsteps 번의 Strang 스텝은
    확산수 d/2 로 2*nsteps 번 explicit FTCS 한 것과 정확히 같다.
    """
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    a = integrate_advection_diffusion_strang_1d(c0, C=0.0, d=0.3, nsteps=100)
    b = integrate_diffusion_1d(c0, d=0.15, nsteps=200, bc="periodic")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_strang_mass_conservation():
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    m0 = np.sum(c0)
    out = integrate_advection_diffusion_strang_1d(
        c0, C=0.4, d=0.3, nsteps=150, scheme="lax_wendroff"
    )
    assert np.isclose(np.sum(out), m0, rtol=1e-10)


def test_lie_and_strang_converge_to_same_limit():
    """dt 를 잘게 쪼개면 Lie 분리와 Strang 분리는 같은 해로 수렴한다.

    두 분리법 모두 일관성(consistency)이 있으므로 dt->0 에서 같은 극한을
    가진다. 따라서 두 결과의 차이는 dt 를 절반으로 줄이면 함께 작아진다.
    (분리법의 정합성/수렴을 실제 함수로 검증하는 테스트.)
    """
    g = Grid1D(0.0, 1.0, 200)
    C, d = 0.8, 0.45
    n = 25
    c0 = gaussian_bump(g.x, center=0.4, width=0.08)

    def diff_at(refine):
        lie = integrate_advection_diffusion_1d(
            c0, C=C / refine, d=d / refine, nsteps=n * refine, scheme="upwind"
        )
        strang = integrate_advection_diffusion_strang_1d(
            c0, C=C / refine, d=d / refine, nsteps=n * refine, scheme="upwind"
        )
        return np.linalg.norm(lie - strang)

    diff_coarse = diff_at(1)
    diff_fine = diff_at(2)
    assert diff_coarse > 0  # 거친 dt 에서는 두 분리법이 분명히 다르다
    assert diff_fine < diff_coarse  # dt 를 줄이면 같은 해로 수렴


def test_steady_advection_diffusion_boundaries():
    """경계값과 단조 증가(0->1) 확인."""
    x = np.linspace(0.0, 1.0, 101)
    c = steady_advection_diffusion(x, u=1.0, K=0.05, length=1.0, c_left=0.0, c_right=1.0)
    assert np.isclose(c[0], 0.0, atol=1e-9)
    assert np.isclose(c[-1], 1.0, atol=1e-9)
    assert np.all(np.diff(c) >= -1e-12)


def test_steady_advection_diffusion_diffusion_limit_linear():
    """K가 매우 크면(Pe->0) 선형 프로파일이 된다."""
    x = np.linspace(0.0, 1.0, 51)
    c = steady_advection_diffusion(x, u=1.0, K=1e6, length=1.0, c_left=0.0, c_right=1.0)
    np.testing.assert_allclose(c, x, atol=1e-4)


def test_steady_advection_diffusion_boundary_layer():
    """Pe가 크면 유출 경계 근처에 경계층 — 중앙 값이 0.5보다 훨씬 작다."""
    x = np.linspace(0.0, 1.0, 101)
    c = steady_advection_diffusion(x, u=1.0, K=0.02, length=1.0, c_left=0.0, c_right=1.0)
    mid = c[np.argmin(np.abs(x - 0.5))]
    assert mid < 0.1
