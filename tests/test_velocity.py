"""2차원 속도장 (균일/회전/double-gyre) 검증."""

from __future__ import annotations

import numpy as np

from advection_diffusion.grids.grid2d import Grid2D
from advection_diffusion.velocity.fields import (
    DOUBLE_GYRE_DOMAIN,
    double_gyre,
    solid_body_rotation,
    uniform,
)


def _divergence(U, V, dx, dy):
    """중심차분 발산 (주기 가정)."""
    dudx = (np.roll(U, -1, axis=1) - np.roll(U, 1, axis=1)) / (2 * dx)
    dvdy = (np.roll(V, -1, axis=0) - np.roll(V, 1, axis=0)) / (2 * dy)
    return dudx + dvdy


def test_uniform_constant():
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=10, ny=10)
    U, V = uniform(g.X, g.Y, u0=2.0, v0=-1.0)
    assert np.allclose(U, 2.0)
    assert np.allclose(V, -1.0)


def test_rotation_center_is_still():
    """회전 중심에서는 속도가 0 이다."""
    U, V = solid_body_rotation(np.array([0.5]), np.array([0.5]), omega=1.0)
    assert np.isclose(U[0], 0.0)
    assert np.isclose(V[0], 0.0)


def test_rotation_is_divergence_free():
    g = Grid2D(-1.0, 1.0, -1.0, 1.0, nx=40, ny=40)
    U, V = solid_body_rotation(g.X, g.Y, omega=1.0, xc=0.0, yc=0.0)
    div = _divergence(U, V, g.dx, g.dy)
    assert np.max(np.abs(div)) < 1e-10


def test_rotation_perpendicular_to_radius():
    """속도는 반지름 벡터에 수직 (강체 회전)."""
    g = Grid2D(-1.0, 1.0, -1.0, 1.0, nx=20, ny=20)
    U, V = solid_body_rotation(g.X, g.Y, omega=1.3, xc=0.0, yc=0.0)
    dot = g.X * U + g.Y * V
    assert np.max(np.abs(dot)) < 1e-10


def test_double_gyre_domain_constant():
    assert DOUBLE_GYRE_DOMAIN == ((0.0, 2.0), (0.0, 1.0))


def test_double_gyre_zero_normal_velocity_on_walls():
    """double-gyre 는 모든 벽에서 법선속도가 0 (닫힌 도메인)."""
    (x0, x1), (y0, y1) = DOUBLE_GYRE_DOMAIN
    y = np.linspace(y0, y1, 50)
    x = np.linspace(x0, x1, 50)
    for t in (0.0, 2.5, 7.0):
        # x=0, x=2 벽: u=0
        u_left, _ = double_gyre(np.full_like(y, x0), y, t=t)
        u_right, _ = double_gyre(np.full_like(y, x1), y, t=t)
        assert np.max(np.abs(u_left)) < 1e-12
        assert np.max(np.abs(u_right)) < 1e-12
        # y=0, y=1 벽: v=0
        _, v_bot = double_gyre(x, np.full_like(x, y0), t=t)
        _, v_top = double_gyre(x, np.full_like(x, y1), t=t)
        assert np.max(np.abs(v_bot)) < 1e-12
        assert np.max(np.abs(v_top)) < 1e-12


def test_double_gyre_divergence_free_interior():
    g = Grid2D(0.0, 2.0, 0.0, 1.0, nx=100, ny=50)
    U, V = double_gyre(g.X, g.Y, t=1.7)
    # 내부에서 발산 ~ 0 (이산오차 제외)
    div = _divergence(U, V, g.dx, g.dy)
    assert np.max(np.abs(div[2:-2, 2:-2])) < 1e-2
