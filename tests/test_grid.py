"""Grid1D 셀 중심 격자 검증."""

from __future__ import annotations

import numpy as np

from advection_diffusion.grids.grid1d import Grid1D


def test_spacing_and_length():
    g = Grid1D(0.0, 1.0, 100)
    assert np.isclose(g.dx, 0.01)
    assert np.isclose(g.length, 1.0)
    assert g.x.shape == (100,)


def test_cell_centers():
    """셀 중심은 x_min+dx/2 에서 시작해 x_max-dx/2 에서 끝난다."""
    g = Grid1D(0.0, 1.0, 100)
    assert np.isclose(g.x[0], 0.005)
    assert np.isclose(g.x[-1], 0.995)


def test_courant_and_diffusion_number():
    g = Grid1D(0.0, 1.0, 100)  # dx = 0.01
    assert np.isclose(g.courant(2.0, 0.001), 2.0 * 0.001 / 0.01)
    assert np.isclose(g.diffusion_number(0.5, 0.001), 0.5 * 0.001 / 0.01**2)


def test_integral_of_constant():
    """상수 1 장의 적분은 도메인 길이와 같다."""
    g = Grid1D(0.0, 2.0, 50)
    assert np.isclose(g.integral(np.ones(50)), 2.0)


def test_invalid_arguments():
    import pytest

    with pytest.raises(ValueError):
        Grid1D(0.0, 1.0, 0)
    with pytest.raises(ValueError):
        Grid1D(1.0, 0.0, 10)
