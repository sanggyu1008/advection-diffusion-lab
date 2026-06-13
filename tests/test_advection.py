"""1차원 이류 스킴 검증 (안정성, 보존, 수치확산)."""

from __future__ import annotations

import numpy as np

from advection_diffusion.analytic.solutions import gaussian_bump
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.advection import (
    SCHEMES,
    advect_1d,
    step_upwind,
)


def _weighted_variance(x, c):
    """비음수 장을 가중치로 본 2차 모멘트(분산)."""
    w = c / np.sum(c)
    mean = np.sum(w * x)
    return np.sum(w * (x - mean) ** 2)


def test_constant_field_unchanged_all_schemes():
    """상수 장은 어떤 스킴으로도 변하지 않는다."""
    c0 = np.full(100, 3.0)
    for name in SCHEMES:
        out = advect_1d(c0, C=0.5, nsteps=10, scheme=name)
        np.testing.assert_allclose(out, c0, atol=1e-12)


def test_mass_conservation_periodic():
    """주기경계에서 모든 스킴이 총합(질량)을 보존한다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.05)
    m0 = np.sum(c0)
    for name in SCHEMES:
        out = advect_1d(c0, C=0.4, nsteps=137, scheme=name)
        assert np.isclose(np.sum(out), m0, rtol=1e-10)


def test_one_period_returns_to_start_lax_wendroff():
    """한 주기 적분 후 Lax-Wendroff 가 초기 프로파일을 잘 복원한다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.08)
    C = 0.5
    nsteps = int(g.nx / C)  # 정확히 한 주기 = 400 step
    out = advect_1d(c0, C=C, nsteps=nsteps, scheme="lax_wendroff")
    # 정확해는 c0 자신(한 주기 뒤)
    assert np.max(np.abs(out - c0)) < 0.05


def test_lax_wendroff_more_accurate_than_upwind():
    """매끄러운 프로파일 한 주기 이류에서 LW 오차 < upwind 오차."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.08)
    C = 0.5
    nsteps = int(g.nx / C)
    up = advect_1d(c0, C=C, nsteps=nsteps, scheme="upwind")
    lw = advect_1d(c0, C=C, nsteps=nsteps, scheme="lax_wendroff")
    err_up = np.linalg.norm(up - c0)
    err_lw = np.linalg.norm(lw - c0)
    assert err_lw < err_up


def test_upwind_numerical_diffusion():
    """upwind 는 수치확산 때문에 봉우리가 낮아지고 폭이 넓어진다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.08)
    C = 0.5
    nsteps = int(g.nx / C)
    up = advect_1d(c0, C=C, nsteps=nsteps, scheme="upwind")
    assert np.max(up) < np.max(c0)  # 봉우리 감소
    assert _weighted_variance(g.x, up) > _weighted_variance(g.x, c0)  # 폭 증가


def test_ftcs_unstable_for_advection():
    """FTCS 는 이류방정식에 대해 불안정 — 진폭이 폭발적으로 커진다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = np.sin(2.0 * np.pi * 4.0 * g.x)
    out = advect_1d(c0, C=0.5, nsteps=2000, scheme="ftcs")
    assert np.max(np.abs(out)) > 10.0 * np.max(np.abs(c0))


def test_step_upwind_direction():
    """u<0 (C<0) 이면 오른쪽 셀에서 정보가 들어온다."""
    c = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    # C<0: 왼쪽으로 이동하므로 봉우리 왼쪽 셀이 커진다
    out = step_upwind(c, C=-0.5)
    assert out[1] > out[3]
