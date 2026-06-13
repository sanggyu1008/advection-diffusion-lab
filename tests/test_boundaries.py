"""경계조건(ghost cell)과 Laplacian 검증."""

from __future__ import annotations

import numpy as np
import pytest

from advection_diffusion.boundaries.boundaries import laplacian_1d, pad_ghost_1d


def test_periodic_padding():
    c = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(pad_ghost_1d(c, "periodic"), [3.0, 1.0, 2.0, 3.0, 1.0])


def test_neumann_padding():
    c = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(pad_ghost_1d(c, "neumann"), [1.0, 1.0, 2.0, 3.0, 3.0])


def test_dirichlet_padding():
    """ghost = 2*value - edge 로 face 값이 지정값이 된다."""
    c = np.array([1.0, 2.0, 3.0])
    out = pad_ghost_1d(c, "dirichlet", left_value=0.0, right_value=5.0)
    # 왼쪽 ghost = 2*0 - 1 = -1, 오른쪽 ghost = 2*5 - 3 = 7
    np.testing.assert_allclose(out, [-1.0, 1.0, 2.0, 3.0, 7.0])
    # face 값 확인: (ghost + edge)/2
    assert np.isclose((out[0] + out[1]) / 2, 0.0)
    assert np.isclose((out[-1] + out[-2]) / 2, 5.0)


def test_dirichlet_requires_values():
    with pytest.raises(ValueError):
        pad_ghost_1d(np.array([1.0, 2.0]), "dirichlet")


def test_unknown_bc_raises():
    with pytest.raises(ValueError):
        pad_ghost_1d(np.array([1.0, 2.0]), "free-slip")


def test_laplacian_of_constant_is_zero():
    c = np.full(20, 7.0)
    for bc in ("periodic", "neumann"):
        np.testing.assert_allclose(laplacian_1d(c, bc), 0.0, atol=1e-12)


def test_laplacian_of_linear_zero_interior():
    """선형 장의 2차 미분은 내부에서 0 이다."""
    c = np.linspace(0.0, 10.0, 20)
    lap = laplacian_1d(c, "neumann")
    np.testing.assert_allclose(lap[1:-1], 0.0, atol=1e-12)


def test_laplacian_periodic_sums_to_zero():
    """주기 Laplacian 의 합은 0 (확산이 질량을 보존하는 이유)."""
    rng = np.random.default_rng(0)
    c = rng.standard_normal(50)
    assert np.isclose(np.sum(laplacian_1d(c, "periodic")), 0.0, atol=1e-12)
