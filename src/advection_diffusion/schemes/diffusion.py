"""1차원 확산방정식의 유한차분 스킴.

대상 방정식:

    ∂c/∂t = K ∂^2c/∂x^2

가장 단순한 explicit FTCS(전진 시간, 중심 공간) 스킴:

    c_i^{n+1} = c_i^n + d (c_{i+1}^n - 2 c_i^n + c_{i-1}^n)

여기서 ``d = K dt / dx^2`` 는 확산수이며, von Neumann 분석에서
**안정조건은 d <= 1/2** 이다 (1차원 explicit 기준).

이 모듈은 explicit FTCS 외에 θ-방법(theta-method) 기반의 implicit 스킴도 제공한다.
한 스텝을 다음 선형계로 쓴다.

    (I - θ d L) c^{n+1} = (I + (1-θ) d L) c^n

여기서 L 은 이산 Laplacian 행렬이다.

    - θ = 0   : explicit FTCS   (d <= 1/2 에서만 안정)
    - θ = 1/2 : Crank–Nicolson (무조건 안정, 2차 정확)
    - θ = 1   : implicit BTCS   (무조건 안정, 1차 정확)

경계 처리는 :mod:`advection_diffusion.boundaries` 의 Laplacian 을 재사용한다.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from advection_diffusion.boundaries.boundaries import laplacian_1d


def step_diffusion_ftcs(
    c: np.ndarray,
    d: float,
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
) -> np.ndarray:
    """explicit FTCS 확산 한 스텝.

    Parameters
    ----------
    c : np.ndarray, shape (nx,)
        현재 농도장.
    d : float
        확산수 K dt / dx^2. 안정성을 위해 d <= 0.5 가 필요하다.
    bc : {"periodic", "neumann", "dirichlet"}
        경계조건.
    left_value, right_value : float, optional
        dirichlet 경계의 face 값.
    """
    c = np.asarray(c, dtype=float)
    lap = laplacian_1d(c, bc, left_value=left_value, right_value=right_value)
    return c + d * lap


def integrate_diffusion_1d(
    c0: np.ndarray,
    d: float,
    nsteps: int,
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
    store_all: bool = False,
) -> np.ndarray:
    """explicit FTCS 로 확산방정식을 nsteps 만큼 적분한다.

    Returns
    -------
    np.ndarray
        store_all=True 이면 (nsteps+1, nx), 아니면 (nx,).
    """
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()

    if not store_all:
        for _ in range(nsteps):
            c = step_diffusion_ftcs(
                c, d, bc, left_value=left_value, right_value=right_value
            )
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = step_diffusion_ftcs(
            c, d, bc, left_value=left_value, right_value=right_value
        )
        history[n + 1] = c
    return history


# ---------------------------------------------------------------------------
# implicit / Crank–Nicolson (θ-방법)
# ---------------------------------------------------------------------------


def laplacian_matrix_1d(nx: int, bc: str = "periodic") -> np.ndarray:
    """이산 Laplacian stencil 을 (nx, nx) 행렬 L 로 만든다 (dx^2 미포함).

    ``laplacian_1d`` 와 동일한 차분을 행렬로 표현한 것이다.
    즉 ``L @ c == laplacian_1d(c, bc)`` 가 성립한다 (homogeneous 경계).

    - periodic : 순환(circulant) 삼중대각 + 모서리 wrap.
    - neumann  : 가장자리 행의 대각이 -1 (영-flux, ghost = edge).

    dirichlet 는 경계에서 상수 source 가 생겨 동차(homogeneous) 행렬로
    표현되지 않으므로 여기서는 지원하지 않는다 (explicit 스킴을 쓰거나
    경계 forcing 을 따로 더해야 한다).
    """
    if nx < 2:
        raise ValueError(f"nx는 2 이상이어야 한다. 현재 nx: {nx}")

    main = -2.0 * np.ones(nx)
    off = np.ones(nx - 1)
    L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)

    if bc == "periodic":
        L[0, -1] += 1.0
        L[-1, 0] += 1.0
    elif bc == "neumann":
        # 영-flux: 가장자리에서 ghost = edge 이므로 대각이 -1 이 된다.
        L[0, 0] = -1.0
        L[-1, -1] = -1.0
    elif bc == "dirichlet":
        raise ValueError(
            "dirichlet 는 동차 Laplacian 행렬로 표현되지 않는다 "
            "(경계 source 발생). explicit step_diffusion_ftcs 를 쓰라."
        )
    else:
        raise ValueError(
            f"알 수 없는 bc: {bc!r}. 가능한 값: 'periodic', 'neumann'."
        )
    return L


def integrate_diffusion_theta_1d(
    c0: np.ndarray,
    d: float,
    nsteps: int,
    theta: float = 0.5,
    bc: str = "periodic",
    store_all: bool = False,
) -> np.ndarray:
    """θ-방법으로 확산방정식을 nsteps 만큼 적분한다.

        (I - θ d L) c^{n+1} = (I + (1-θ) d L) c^n

    Parameters
    ----------
    c0 : np.ndarray, shape (nx,)
        초기 농도장.
    d : float
        확산수 K dt / dx^2. θ >= 1/2 이면 d 가 커도 안정하다.
    nsteps : int
        시간적분 step 수.
    theta : float
        0(explicit) / 0.5(Crank–Nicolson) / 1(implicit BTCS).
    bc : {"periodic", "neumann"}
        경계조건 (동차). 두 경우 모두 총 질량을 보존한다.
    store_all : bool
        True 이면 (nsteps+1, nx), 아니면 (nx,).

    Notes
    -----
    좌변 행렬은 한 번만 LU 분해해 두고 매 스텝 재사용한다.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError(f"theta는 [0, 1] 이어야 한다. 현재 theta: {theta}")
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()
    nx = c.size
    L = laplacian_matrix_1d(nx, bc)
    identity = np.eye(nx)
    A = identity - theta * d * L  # 좌변
    B = identity + (1.0 - theta) * d * L  # 우변

    lu = lu_factor(A)

    def one_step(field: np.ndarray) -> np.ndarray:
        return lu_solve(lu, B @ field)

    if not store_all:
        for _ in range(nsteps):
            c = one_step(c)
        return c

    history = np.zeros((nsteps + 1, nx), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = one_step(c)
        history[n + 1] = c
    return history
