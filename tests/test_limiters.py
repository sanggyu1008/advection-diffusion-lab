"""TVD flux limiter 와 flux-form 이류 검증."""

from __future__ import annotations

import numpy as np
import pytest

from advection_diffusion.analytic.solutions import gaussian_bump, square_wave
from advection_diffusion.grids.grid1d import Grid1D
from advection_diffusion.schemes.advection import (
    advect_1d,
    advect_inflow_1d,
    advect_tvd_1d,
)
from advection_diffusion.schemes.limiters import (
    LIMITERS,
    get_limiter,
    minmod,
    superbee,
    van_leer,
)


def test_limiters_zero_for_negative_r():
    """모든 limiter 는 r<=0 (극값/반대기울기)에서 0 이다 (TVD)."""
    r = np.array([-5.0, -1.0, -0.1, 0.0])
    for name, fn in LIMITERS.items():
        if name in ("lax_wendroff",):  # φ=1 상수는 예외
            continue
        np.testing.assert_array_less(fn(r) - 1e-12, 1e-9)
        assert np.all(fn(r) <= 1e-9)


def test_limiters_phi_one_at_r_one():
    """매끄러운 영역(r=1)에서 대표 limiter 들은 φ(1)=1 (Lax-Wendroff)."""
    r = np.array([1.0])
    for fn in (minmod, superbee, van_leer):
        assert np.isclose(fn(r)[0], 1.0)


def test_limiters_in_tvd_region():
    """Sweby TVD 영역: 0 <= φ(r) <= min(2r, 2) (r>0)."""
    r = np.linspace(0.01, 5.0, 200)
    upper = np.minimum(2.0 * r, 2.0)
    for name in ("minmod", "superbee", "van_leer", "mc"):
        phi = get_limiter(name)(r)
        assert np.all(phi >= -1e-12)
        assert np.all(phi <= upper + 1e-12)


def test_unknown_limiter_raises():
    with pytest.raises(ValueError):
        get_limiter("nope")


def test_tvd_upwind_matches_plain_upwind():
    """limiter='upwind' (φ=0) 은 기존 upwind 결과와 같다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.07)
    a = advect_tvd_1d(c0, C=0.5, nsteps=100, limiter="upwind")
    b = advect_1d(c0, C=0.5, nsteps=100, scheme="upwind")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_tvd_lax_wendroff_matches_plain_lw():
    """limiter='lax_wendroff' (φ=1) 은 기존 Lax-Wendroff 와 같다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.07)
    a = advect_tvd_1d(c0, C=0.5, nsteps=100, limiter="lax_wendroff")
    b = advect_1d(c0, C=0.5, nsteps=100, scheme="lax_wendroff")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_tvd_mass_conservation():
    """flux form 이므로 주기경계에서 총 질량이 정확히 보존된다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.06)
    m0 = np.sum(c0)
    for name in ("minmod", "superbee", "van_leer", "mc"):
        out = advect_tvd_1d(c0, C=0.4, nsteps=137, limiter=name)
        assert np.isclose(np.sum(out), m0, rtol=1e-10)


def test_tvd_no_new_extrema_on_square():
    """TVD limiter 는 사각파에서 over/undershoot 를 만들지 않는다."""
    g = Grid1D(0.0, 1.0, 200)
    sq = square_wave(g.x, x_start=0.3, x_end=0.5, amplitude=1.0)
    lo, hi = sq.min(), sq.max()
    for name in ("minmod", "superbee", "van_leer", "mc"):
        out = advect_tvd_1d(sq, C=0.5, nsteps=200, limiter=name)
        assert out.min() >= lo - 1e-9
        assert out.max() <= hi + 1e-9


def test_lax_wendroff_does_overshoot_square():
    """대조군: limiter 없는 Lax-Wendroff 는 사각파에서 0 아래로 내려간다."""
    g = Grid1D(0.0, 1.0, 200)
    sq = square_wave(g.x, x_start=0.3, x_end=0.5, amplitude=1.0)
    out = advect_tvd_1d(sq, C=0.5, nsteps=200, limiter="lax_wendroff")
    assert out.min() < -1e-3


def test_tvd_requires_valid_courant():
    with pytest.raises(ValueError):
        advect_tvd_1d(np.ones(10), C=1.5, nsteps=1, limiter="minmod")


def test_inflow_outflow_steady_state():
    """유입값 1 로 충분히 오래 흘리면 전 구간이 유입값으로 채워진다."""
    nx = 100
    c0 = np.zeros(nx)
    out = advect_inflow_1d(c0, C=0.8, nsteps=500, inflow=1.0)
    np.testing.assert_allclose(out, 1.0, atol=1e-6)


def test_inflow_outflow_transports_right():
    """초기 덩어리가 오른쪽 경계로 빠져나가 총 질량이 줄어든다."""
    g = Grid1D(0.0, 1.0, 200)
    c0 = gaussian_bump(g.x, center=0.5, width=0.05)
    m0 = np.sum(c0)
    out = advect_inflow_1d(c0, C=0.8, nsteps=400, inflow=0.0)
    assert np.sum(out) < 0.5 * m0
