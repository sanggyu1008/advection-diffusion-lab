"""2차원 이류-확산 솔버 (차원 분리 + 유한체적 donor-cell).

대상 방정식:

    ∂c/∂t + u ∂c/∂x + v ∂c/∂y = K (∂²c/∂x² + ∂²c/∂y²)

이류는 **차원 분리(dimensional splitting)** 로 x 방향 한 번, y 방향 한 번
1차원 풍상차분을 적용한다. 단, 속도장이 공간에 따라 변하므로(회전·double-gyre)
보존성을 위해 **유한체적 flux form (donor-cell)** 으로 푼다.

x 방향 face 플럭스 (셀 i 와 i+1 사이, face 속도 u_f):

    F_{i+1/2} = u_f * (c_i      if u_f >= 0 else c_{i+1})
    c_i  <-  c_i - (Δt/Δx)(F_{i+1/2} - F_{i-1/2})

face 속도를 face 중심에서 평가하면 내부 face 플럭스가 인접 두 셀에 부호만
바꿔 더해지므로(telescoping), 총 질량 변화는 **도메인 경계 플럭스만으로** 결정된다.

    - periodic        : 경계가 서로 감싸져 총 질량 정확히 보존.
    - closed (no-flux): 경계 face 플럭스를 0 으로 두어 총 질량 정확히 보존.

확산은 5-점 explicit Laplacian (periodic 또는 neumann) 으로 더한다.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from advection_diffusion.grids.grid2d import Grid2D

#: 속도장 함수 시그니처: (X, Y, t) -> (U, V)
VelocityFn = Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]]


def _advect_x(c: np.ndarray, uf: np.ndarray, dt: float, dx: float, closed: bool):
    """x 방향 donor-cell 이류 한 스텝.

    Parameters
    ----------
    c : (ny, nx) 농도장.
    uf : (ny, nx+1) x-face 법선속도.
    """
    c_left = np.concatenate([c[:, -1:], c], axis=1)  # face 왼쪽 셀 (ny, nx+1)
    c_right = np.concatenate([c, c[:, :1]], axis=1)  # face 오른쪽 셀 (ny, nx+1)
    flux = np.where(uf >= 0.0, uf * c_left, uf * c_right)
    if closed:
        flux[:, 0] = 0.0
        flux[:, -1] = 0.0
    return c - (dt / dx) * (flux[:, 1:] - flux[:, :-1])


def _advect_y(c: np.ndarray, vf: np.ndarray, dt: float, dy: float, closed: bool):
    """y 방향 donor-cell 이류 한 스텝.

    Parameters
    ----------
    c : (ny, nx) 농도장.
    vf : (ny+1, nx) y-face 법선속도.
    """
    c_below = np.concatenate([c[-1:, :], c], axis=0)  # face 아래 셀 (ny+1, nx)
    c_above = np.concatenate([c, c[:1, :]], axis=0)  # face 위 셀 (ny+1, nx)
    flux = np.where(vf >= 0.0, vf * c_below, vf * c_above)
    if closed:
        flux[0, :] = 0.0
        flux[-1, :] = 0.0
    return c - (dt / dy) * (flux[1:, :] - flux[:-1, :])


def laplacian_2d(c: np.ndarray, dx: float, dy: float, bc: str = "periodic"):
    """5-점 2차원 Laplacian ∂²c/∂x² + ∂²c/∂y² (dx, dy 포함).

    bc="periodic" 는 ``np.roll``, bc="neumann" 는 가장자리 복제(영-flux)로 처리.
    """
    if bc == "periodic":
        cxx = (np.roll(c, -1, axis=1) - 2.0 * c + np.roll(c, 1, axis=1)) / dx**2
        cyy = (np.roll(c, -1, axis=0) - 2.0 * c + np.roll(c, 1, axis=0)) / dy**2
        return cxx + cyy
    if bc == "neumann":
        p = np.pad(c, 1, mode="edge")  # 가장자리 복제 → face 도함수 0
        cxx = (p[1:-1, 2:] - 2.0 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dx**2
        cyy = (p[2:, 1:-1] - 2.0 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / dy**2
        return cxx + cyy
    raise ValueError(f"알 수 없는 bc: {bc!r}. 가능한 값: 'periodic', 'neumann'.")


def integrate_advection_diffusion_2d(
    c0: np.ndarray,
    grid: Grid2D,
    velocity_fn: VelocityFn,
    dt: float,
    nsteps: int,
    K: float = 0.0,
    t0: float = 0.0,
    closed: bool = False,
    bc_diffuse: str = "periodic",
    strang: bool = False,
    store_every: int = 0,
) -> np.ndarray:
    """2차원 이류-확산을 차원 분리로 nsteps 만큼 적분한다.

    한 스텝(기본, Lie 분리):  이류-x → 이류-y → 확산.
    ``strang=True`` 이면 대칭 분리:  이류-x(Δt/2) → 이류-y(Δt/2) → 확산(Δt)
    → 이류-y(Δt/2) → 이류-x(Δt/2).

    Parameters
    ----------
    c0 : np.ndarray, shape (ny, nx)
        초기 농도장.
    grid : Grid2D
        격자.
    velocity_fn : callable
        ``(X, Y, t) -> (U, V)``. face 중심에서 평가된다.
    dt : float
        시간간격.
    nsteps : int
        스텝 수.
    K : float
        확산계수 (0 이면 순수 이류).
    t0 : float
        시작 시각 (시간의존 속도장용).
    closed : bool
        True 이면 도메인 경계를 닫아(no-flux) 둔다 (벽). False 면 periodic.
    bc_diffuse : {"periodic", "neumann"}
        확산 항의 경계조건.
    strang : bool
        Strang(대칭) 분리 사용 여부.
    store_every : int
        0 이면 마지막 장만 (ny, nx) 반환. n>0 이면 n 스텝마다 저장한
        (nframes, ny, nx) 스택을 반환한다 (초기장 포함).

    Returns
    -------
    np.ndarray
        store_every 에 따라 (ny, nx) 또는 (nframes, ny, nx).
    """
    if nsteps < 0:
        raise ValueError(f"nsteps는 0 이상이어야 한다. 현재 nsteps: {nsteps}")

    c = np.asarray(c0, dtype=float).copy()
    dx, dy = grid.dx, grid.dy

    # face 중심 메쉬는 시간에 무관하므로 한 번만 만든다.
    Xfx, Yfx = grid.x_face_mesh()  # (ny, nx+1)
    Xfy, Yfy = grid.y_face_mesh()  # (ny+1, nx)

    def face_velocities(t: float):
        uf = velocity_fn(Xfx, Yfx, t)[0]  # x-face 의 u 성분
        vf = velocity_fn(Xfy, Yfy, t)[1]  # y-face 의 v 성분
        return uf, vf

    def diffuse(field: np.ndarray, dt_local: float) -> np.ndarray:
        if K == 0.0:
            return field
        return field + K * dt_local * laplacian_2d(field, dx, dy, bc_diffuse)

    def one_step(field: np.ndarray, t: float) -> np.ndarray:
        if not strang:
            uf, vf = face_velocities(t)
            field = _advect_x(field, uf, dt, dx, closed)
            field = _advect_y(field, vf, dt, dy, closed)
            field = diffuse(field, dt)
            return field
        # Strang: x(½) y(½) | diffuse(1) | y(½) x(½)
        uf, vf = face_velocities(t)
        field = _advect_x(field, uf, 0.5 * dt, dx, closed)
        field = _advect_y(field, vf, 0.5 * dt, dy, closed)
        field = diffuse(field, dt)
        uf2, vf2 = face_velocities(t + dt)
        field = _advect_y(field, vf2, 0.5 * dt, dy, closed)
        field = _advect_x(field, uf2, 0.5 * dt, dx, closed)
        return field

    if store_every <= 0:
        t = t0
        for _ in range(nsteps):
            c = one_step(c, t)
            t += dt
        return c

    frames = [c.copy()]
    t = t0
    for n in range(nsteps):
        c = one_step(c, t)
        t += dt
        if (n + 1) % store_every == 0:
            frames.append(c.copy())
    return np.stack(frames, axis=0)
