"""Grid2D 셀 중심 2차원 격자 검증."""

from __future__ import annotations

import numpy as np
import pytest

from advection_diffusion.grids.grid2d import Grid2D


def test_shape_and_spacing():
    g = Grid2D(0.0, 2.0, 0.0, 1.0, nx=40, ny=20)
    assert np.isclose(g.dx, 0.05)
    assert np.isclose(g.dy, 0.05)
    assert g.shape == (20, 40)
    assert g.X.shape == (20, 40)
    assert g.Y.shape == (20, 40)


def test_cell_centers():
    g = Grid2D(0.0, 1.0, 0.0, 1.0, nx=10, ny=10)
    assert np.isclose(g.x[0], 0.05)
    assert np.isclose(g.x[-1], 0.95)
    assert np.isclose(g.y[0], 0.05)
    assert np.isclose(g.y[-1], 0.95)


def test_mesh_orientation():
    """X 는 열(축1)을 따라, Y 는 행(축0)을 따라 증가한다."""
    g = Grid2D(0.0, 2.0, 0.0, 1.0, nx=4, ny=3)
    assert np.all(np.diff(g.X, axis=1) > 0)
    assert np.all(np.diff(g.Y, axis=0) > 0)
    np.testing.assert_allclose(np.diff(g.X, axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.diff(g.Y, axis=1), 0.0, atol=1e-12)


def test_face_meshes():
    g = Grid2D(0.0, 2.0, 0.0, 1.0, nx=4, ny=3)
    assert g.x_faces().shape == (5,)
    assert g.y_faces().shape == (4,)
    Xfx, Yfx = g.x_face_mesh()
    assert Xfx.shape == (3, 5)
    Xfy, Yfy = g.y_face_mesh()
    assert Xfy.shape == (4, 4)
    # face 좌표는 경계에서 시작/끝
    assert np.isclose(g.x_faces()[0], 0.0)
    assert np.isclose(g.x_faces()[-1], 2.0)


def test_integral_of_constant():
    g = Grid2D(0.0, 2.0, 0.0, 3.0, nx=20, ny=30)
    assert np.isclose(g.integral(np.ones(g.shape)), 6.0)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Grid2D(0.0, 1.0, 0.0, 1.0, nx=0, ny=10)
    with pytest.raises(ValueError):
        Grid2D(1.0, 0.0, 0.0, 1.0, nx=10, ny=10)
