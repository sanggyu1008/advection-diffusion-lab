"""1차원 선형 이류방정식의 유한차분 스킴 (주기경계).

대상 방정식:

    ∂c/∂t + u ∂c/∂x = 0

정확해는 초기 프로파일이 모양을 유지한 채 속도 u 로 이동하는 것이다:
``c(x, t) = c0(x - u t)``. 좋은 수치 스킴이라면 이 이동을 모양을 거의 망가뜨리지
않고 재현해야 한다.

모든 스킴은 부호 있는 Courant 수 ``C = u dt / dx`` 만으로 한 스텝을 전진한다.
공간 차분은 주기경계를 가정하고 ``np.roll`` 로 이웃 셀을 가져온다.

    roll(c,  1)[i] = c[i-1]   (왼쪽 이웃)
    roll(c, -1)[i] = c[i+1]   (오른쪽 이웃)

스킴별 특징:

- FTCS (중심차분) : 2차 정확하지만 이류방정식에 대해 **무조건 불안정**.
- upwind (1차)    : |C| <= 1 에서 안정. 단조롭지만 **수치확산(numerical diffusion)** 이 크다.
- Lax-Wendroff(2차): |C| <= 1 에서 안정. 정확하지만 불연속 근처에서 **수치분산(분산성 진동)** 이 생긴다.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from advection_diffusion.schemes.limiters import get_limiter


def step_ftcs(c: np.ndarray, C: float) -> np.ndarray:
    """FTCS(중심차분) 한 스텝. 이류방정식에 대해 무조건 불안정하다.

        c_i^{n+1} = c_i^n - (C/2) (c_{i+1} - c_{i-1})
    """
    c = np.asarray(c, dtype=float)
    cp = np.roll(c, 1)  # c_{i-1}
    cn = np.roll(c, -1)  # c_{i+1}
    return c - 0.5 * C * (cn - cp)


def step_upwind(c: np.ndarray, C: float) -> np.ndarray:
    """1차 풍상차분(upwind) 한 스텝. |C| <= 1 에서 안정, 수치확산이 크다.

    부호에 따라 바람이 불어오는 쪽(upwind)에서 차분한다.

        u > 0 :  c_i^{n+1} = c_i - C (c_i - c_{i-1})
        u < 0 :  c_i^{n+1} = c_i - C (c_{i+1} - c_i)
    """
    c = np.asarray(c, dtype=float)
    cp = np.roll(c, 1)  # c_{i-1}
    cn = np.roll(c, -1)  # c_{i+1}
    c_plus = max(C, 0.0)
    c_minus = min(C, 0.0)
    return c - c_plus * (c - cp) - c_minus * (cn - c)


def step_lax_wendroff(c: np.ndarray, C: float) -> np.ndarray:
    """Lax-Wendroff(2차) 한 스텝. |C| <= 1 에서 안정, 불연속 근처에 분산성 진동.

        c_i^{n+1} = c_i - (C/2)(c_{i+1} - c_{i-1})
                        + (C^2/2)(c_{i+1} - 2 c_i + c_{i-1})
    """
    c = np.asarray(c, dtype=float)
    cp = np.roll(c, 1)  # c_{i-1}
    cn = np.roll(c, -1)  # c_{i+1}
    return c - 0.5 * C * (cn - cp) + 0.5 * C**2 * (cn - 2.0 * c + cp)


#: 이름 -> 한-스텝 함수 매핑
SCHEMES: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "ftcs": step_ftcs,
    "upwind": step_upwind,
    "lax_wendroff": step_lax_wendroff,
}


def advect_1d(
    c0: np.ndarray,
    C: float,
    nsteps: int,
    scheme: str = "upwind",
    store_all: bool = False,
) -> np.ndarray:
    """주기경계 1차원 선형 이류를 nsteps 만큼 적분한다.

    Parameters
    ----------
    c0 : np.ndarray, shape (nx,)
        초기 농도장.
    C : float
        부호 있는 Courant 수 u dt / dx.
    nsteps : int
        시간적분 step 수.
    scheme : {"ftcs", "upwind", "lax_wendroff"}
        사용할 이류 스킴.
    store_all : bool
        True 이면 모든 시점의 장을 (nsteps+1, nx) 로 반환한다.
        False 이면 마지막 시점의 장 (nx,) 만 반환한다.

    Returns
    -------
    np.ndarray
        store_all 에 따라 (nsteps+1, nx) 또는 (nx,).
    """
    if scheme not in SCHEMES:
        raise ValueError(
            f"알 수 없는 scheme: {scheme!r}. 가능한 값: {list(SCHEMES)}"
        )
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    step = SCHEMES[scheme]
    c = np.asarray(c0, dtype=float).copy()

    if not store_all:
        for _ in range(nsteps):
            c = step(c, C)
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = step(c, C)
        history[n + 1] = c
    return history


# ---------------------------------------------------------------------------
# 유한체적 flux form: TVD limiter, 경계조건(inflow/outflow)
# ---------------------------------------------------------------------------


def step_tvd(c: np.ndarray, C: float, limiter: str = "minmod") -> np.ndarray:
    """flux-limited 고해상도 이류 한 스텝 (u>0, 주기경계).

    face i+1/2 의 flux 를 1차 풍상 + limiter 보정으로 쓴다.

        F_{i+1/2} = c_i + ½(1 - C) φ(r_i) (c_{i+1} - c_i)
        r_i = (c_i - c_{i-1}) / (c_{i+1} - c_i)
        c_i^{n+1} = c_i - C (F_{i+1/2} - F_{i-1/2})

    φ=0 이면 upwind, φ=1 이면 Lax-Wendroff 가 된다. 0 < C <= 1 을 가정한다.
    flux form 이라 주기경계에서 총 질량이 정확히 보존된다.
    """
    c = np.asarray(c, dtype=float)
    cm = np.roll(c, 1)  # c_{i-1}
    cp = np.roll(c, -1)  # c_{i+1}
    dminus = c - cm
    dplus = cp - c
    # r = dminus/dplus, 분모가 0이면 r=0 (limiter 가 upwind 로 떨어짐)
    safe = np.abs(dplus) > 1e-12
    r = np.where(safe, dminus / np.where(safe, dplus, 1.0), 0.0)
    phi = get_limiter(limiter)(r)
    flux = c + 0.5 * (1.0 - C) * phi * dplus  # F_{i+1/2}, index i
    flux_im = np.roll(flux, 1)  # F_{i-1/2}
    return c - C * (flux - flux_im)


def advect_tvd_1d(
    c0: np.ndarray,
    C: float,
    nsteps: int,
    limiter: str = "minmod",
    store_all: bool = False,
) -> np.ndarray:
    """주기경계 TVD 이류를 nsteps 만큼 적분한다 (u>0).

    Parameters
    ----------
    limiter : {"upwind", "lax_wendroff", "minmod", "superbee", "van_leer", "mc"}
        사용할 flux limiter.
    """
    if not 0.0 < C <= 1.0:
        raise ValueError(f"step_tvd 는 0 < C <= 1 을 가정한다. 현재 C: {C}")
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()
    if not store_all:
        for _ in range(nsteps):
            c = step_tvd(c, C, limiter)
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = step_tvd(c, C, limiter)
        history[n + 1] = c
    return history


def step_upwind_inflow(c: np.ndarray, C: float, inflow: float = 0.0) -> np.ndarray:
    """유한체적 1차 풍상 한 스텝 (u>0, **유입/유출 경계**, 비주기).

    왼쪽 경계로 농도 ``inflow`` 가 들어오고 오른쪽 경계로 빠져나간다.

        F_0 = inflow,   F_{i+1/2} = c_i   (u>0 donor cell)
        c_i^{n+1} = c_i - C (F_{i+1/2} - F_{i-1/2})

    유입≠유출이면 총 질량은 보존되지 않는다(물리적으로 경계로 드나든다).
    """
    c = np.asarray(c, dtype=float)
    n = c.size
    flux = np.empty(n + 1)
    flux[0] = inflow  # 왼쪽 경계 유입
    flux[1:] = c  # F_{k} = c_{k-1}, 내부+오른쪽 유출
    return c - C * (flux[1:] - flux[:-1])


def advect_inflow_1d(
    c0: np.ndarray,
    C: float,
    nsteps: int,
    inflow: float = 0.0,
    store_all: bool = False,
) -> np.ndarray:
    """유입/유출 경계의 1차 풍상 이류를 nsteps 만큼 적분한다 (u>0)."""
    if not 0.0 < C <= 1.0:
        raise ValueError(f"0 < C <= 1 을 가정한다. 현재 C: {C}")
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()
    if not store_all:
        for _ in range(nsteps):
            c = step_upwind_inflow(c, C, inflow)
        return c

    history = np.zeros((nsteps + 1, c.size), dtype=float)
    history[0] = c
    for n in range(nsteps):
        c = step_upwind_inflow(c, C, inflow)
        history[n + 1] = c
    return history
