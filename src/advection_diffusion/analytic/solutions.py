"""해석해와 초기 프로파일.

수치 스킴을 검증하려면 정확해와 비교해야 한다. 이 모듈은

- 초기 프로파일(가우시안 bump, 사인파, 사각파)과
- 그것들의 정확한 시간발전(이류: 평행이동, 확산: 가우시안 퍼짐)

을 제공한다.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def gaussian_bump(
    x: np.ndarray,
    center: float = 0.5,
    width: float = 0.05,
    amplitude: float = 1.0,
) -> np.ndarray:
    """가우시안 형태의 매끄러운 초기 프로파일.

    ``amplitude * exp(-(x-center)^2 / (2 width^2))``.
    width 가 도메인에 비해 충분히 작으면 사실상 주기적(끝에서 ≈0)이다.
    """
    x = np.asarray(x, dtype=float)
    return amplitude * np.exp(-((x - center) ** 2) / (2.0 * width**2))


def sine_wave(x: np.ndarray, wavenumber: int = 1, length: float = 1.0) -> np.ndarray:
    """주기 도메인에서 정확히 주기적인 사인파 초기 프로파일."""
    x = np.asarray(x, dtype=float)
    return np.sin(2.0 * np.pi * wavenumber * x / length)


def square_wave(
    x: np.ndarray,
    x_start: float = 0.3,
    x_end: float = 0.5,
    amplitude: float = 1.0,
) -> np.ndarray:
    """불연속(사각파) 초기 프로파일. 스킴의 진동/확산을 드러내는 데 쓴다."""
    x = np.asarray(x, dtype=float)
    return np.where((x >= x_start) & (x <= x_end), amplitude, 0.0)


def advected_exact(
    profile_func: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    t: float,
    u: float,
    x_min: float,
    length: float,
) -> np.ndarray:
    """주기 도메인에서 초기 프로파일을 속도 u 로 t 만큼 이류한 정확해.

    ``c(x, t) = c0(x - u t)`` 를 주기 [x_min, x_min+length) 안으로 감싸서 계산한다.
    """
    x = np.asarray(x, dtype=float)
    xi = x_min + np.mod(x - u * t - x_min, length)
    return profile_func(xi)


def diffusion_gaussian(
    x: np.ndarray,
    t: float,
    K: float,
    center: float = 0.5,
    sigma0: float = 0.05,
    mass: float = 1.0,
) -> np.ndarray:
    """확산방정식의 가우시안 정확해.

    초기 가우시안(폭 sigma0)이 확산하면 폭이
    ``sigma(t)^2 = sigma0^2 + 2 K t`` 로 커지고, 총 질량은 보존된다.

        c(x, t) = mass / sqrt(2 pi sigma^2) * exp(-(x-center)^2 / (2 sigma^2))

    여기서 mass 는 ∫ c dx 이다 (무한 도메인 가정).
    """
    x = np.asarray(x, dtype=float)
    sigma2 = sigma0**2 + 2.0 * K * t
    norm = mass / np.sqrt(2.0 * np.pi * sigma2)
    return norm * np.exp(-((x - center) ** 2) / (2.0 * sigma2))


def steady_advection_diffusion(
    x: np.ndarray,
    u: float,
    K: float,
    length: float,
    c_left: float = 0.0,
    c_right: float = 1.0,
    x_min: float = 0.0,
) -> np.ndarray:
    """정상상태 1차원 이류-확산 경계값문제의 해석해.

    방정식과 경계조건:

        u c' = K c'',   c(x_min) = c_left,   c(x_min + length) = c_right

    Péclet 수 ``Pe = u * length / K`` 로 쓰면 해는

        c(ξ) = c_left + (c_right - c_left) * (e^{Pe ξ/L} - 1) / (e^{Pe} - 1),
        ξ = x - x_min

    이다. ``Pe`` 가 크면(이류 우세) 유출(downstream) 경계 근처에 얇은
    **경계층(boundary layer)** 이 생긴다. ``Pe -> 0`` (확산 우세) 극한은
    선형 프로파일이다.

    수치 안정성을 위해 ``expm1`` 을 쓰고, Pe≈0 은 선형으로 처리한다.
    """
    x = np.asarray(x, dtype=float)
    xi = (x - x_min) / length  # 0..1 정규화 좌표
    Pe = u * length / K
    if abs(Pe) < 1e-12:
        profile = xi
    else:
        profile = np.expm1(Pe * xi) / np.expm1(Pe)
    return c_left + (c_right - c_left) * profile
