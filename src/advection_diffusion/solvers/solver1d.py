"""1차원 이류-확산 결합 솔버 (연산자 분리).

대상 방정식:

    ∂c/∂t + u ∂c/∂x = K ∂^2c/∂x^2

연산자 분리(operator splitting)로 한 스텝을 (1) 이류 → (2) 확산 순서로 푼다.
이류는 주기경계를 가정하고(:func:`advect_1d`), 확산은 임의의 경계조건을 받는다.
주기경계로 맞춰 쓰면 두 과정이 일관된다.

Stage 3 노트북에서 통합 스킴/Strang splitting 과 비교할 기준 구현이다.
"""

from __future__ import annotations

import numpy as np

from advection_diffusion.schemes.advection import advect_1d
from advection_diffusion.schemes.diffusion import step_diffusion_ftcs


def integrate_advection_diffusion_1d(
    c0: np.ndarray,
    C: float,
    d: float,
    nsteps: int,
    scheme: str = "upwind",
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
    store_all: bool = False,
) -> np.ndarray:
    """이류-확산을 연산자 분리로 nsteps 만큼 적분한다.

    각 스텝: c -> 이류 한 스텝(scheme) -> 확산 한 스텝(FTCS).

    Parameters
    ----------
    c0 : np.ndarray, shape (nx,)
        초기 농도장.
    C : float
        Courant 수 u dt / dx.
    d : float
        확산수 K dt / dx^2 (d <= 0.5 권장).
    nsteps : int
        시간적분 step 수.
    scheme : {"ftcs", "upwind", "lax_wendroff"}
        이류 스킴.
    bc : {"periodic", "neumann", "dirichlet"}
        확산 단계의 경계조건.
    left_value, right_value : float, optional
        dirichlet 경계의 face 값.
    store_all : bool
        True 이면 (nsteps+1, nx), 아니면 (nx,).
    """
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()

    def one_step(field: np.ndarray) -> np.ndarray:
        field = advect_1d(field, C, nsteps=1, scheme=scheme, store_all=False)
        field = step_diffusion_ftcs(
            field, d, bc, left_value=left_value, right_value=right_value
        )
        return field

    if not store_all:
        for _ in range(nsteps):
            c = one_step(c)
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = one_step(c)
        history[n + 1] = c
    return history


def integrate_advection_diffusion_strang_1d(
    c0: np.ndarray,
    C: float,
    d: float,
    nsteps: int,
    scheme: str = "lax_wendroff",
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
    store_all: bool = False,
) -> np.ndarray:
    """이류-확산을 **Strang 분리**로 nsteps 만큼 적분한다.

    각 스텝을 대칭으로 쪼갠다:

        확산(Δt/2) → 이류(Δt) → 확산(Δt/2)

    단순(Lie) 분리는 분리오차가 O(Δt) 인 반면, Strang 분리는 O(Δt^2) 이다.
    확산을 반 스텝씩 쓰므로 확산수는 ``d/2`` 를 넘긴다.

    Parameters
    ----------
    동일 인자는 :func:`integrate_advection_diffusion_1d` 와 같다.
    확산 반-스텝의 안정조건은 ``d/2 <= 1/2`` (즉 ``d <= 1``) 이다.
    """
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()
    half_d = 0.5 * d

    def diffuse_half(field: np.ndarray) -> np.ndarray:
        return step_diffusion_ftcs(
            field, half_d, bc, left_value=left_value, right_value=right_value
        )

    def one_step(field: np.ndarray) -> np.ndarray:
        field = diffuse_half(field)
        field = advect_1d(field, C, nsteps=1, scheme=scheme, store_all=False)
        field = diffuse_half(field)
        return field

    if not store_all:
        for _ in range(nsteps):
            c = one_step(c)
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = one_step(c)
        history[n + 1] = c
    return history
