"""해석해/초기 프로파일 검증."""

from __future__ import annotations

import numpy as np

from advection_diffusion.analytic.solutions import (
    advected_exact,
    diffusion_gaussian,
    gaussian_bump,
    sine_wave,
)


def test_gaussian_peak_at_center():
    x = np.linspace(0.0, 1.0, 201)
    c = gaussian_bump(x, center=0.5, width=0.05, amplitude=2.0)
    assert np.isclose(c[np.argmin(np.abs(x - 0.5))], 2.0, atol=1e-6)


def test_advected_exact_full_period_returns():
    """한 주기(거리 = length) 이류하면 원래 모양으로 돌아온다."""
    x = np.linspace(0.0, 1.0, 200, endpoint=False)
    f = lambda xx: sine_wave(xx, wavenumber=2, length=1.0)
    c0 = f(x)
    # u*t = length 이면 한 주기
    shifted = advected_exact(f, x, t=1.0, u=1.0, x_min=0.0, length=1.0)
    np.testing.assert_allclose(shifted, c0, atol=1e-10)


def test_advected_exact_shift():
    """u*t 만큼 평행이동했는지 확인."""
    x = np.linspace(0.0, 1.0, 1000, endpoint=False)
    f = lambda xx: gaussian_bump(xx, center=0.3, width=0.03)
    shifted = advected_exact(f, x, t=0.2, u=1.0, x_min=0.0, length=1.0)
    # 봉우리가 0.3 + 0.2 = 0.5 로 이동
    assert np.isclose(x[np.argmax(shifted)], 0.5, atol=0.01)


def test_diffusion_gaussian_variance():
    """diffusion_gaussian 의 분산이 sigma0^2 + 2 K t 와 일치."""
    x = np.linspace(-2.0, 2.0, 4001)
    K, sigma0, t = 0.05, 0.1, 1.0
    c = diffusion_gaussian(x, t=t, K=K, center=0.0, sigma0=sigma0, mass=1.0)
    dx = x[1] - x[0]
    mass = np.sum(c) * dx
    mean = np.sum(x * c) * dx / mass
    var = np.sum((x - mean) ** 2 * c) * dx / mass
    assert np.isclose(mass, 1.0, rtol=1e-4)
    assert np.isclose(var, sigma0**2 + 2.0 * K * t, rtol=1e-3)


def test_diffusion_gaussian_t0_matches_initial():
    """t=0 에서는 폭 sigma0 인 가우시안과 같다."""
    x = np.linspace(-1.0, 1.0, 401)
    sigma0 = 0.1
    mass = np.sqrt(2.0 * np.pi) * sigma0  # amplitude 1 가우시안의 질량
    c = diffusion_gaussian(x, t=0.0, K=0.05, center=0.0, sigma0=sigma0, mass=mass)
    expected = gaussian_bump(x, center=0.0, width=sigma0, amplitude=1.0)
    np.testing.assert_allclose(c, expected, atol=1e-10)
