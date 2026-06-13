"""2차원 셀 중심(cell-centered) 균일 격자.

:class:`~advection_diffusion.grids.grid1d.Grid1D` 의 2차원 확장이다.
셀 중심 좌표는 각 축에서 1차원과 동일하게 배치된다.

    x_i = x_min + (i + 0.5) * dx,   i = 0, ..., nx-1
    y_j = y_min + (j + 0.5) * dy,   j = 0, ..., ny-1

농도장 ``c`` 는 **shape (ny, nx)** 로 둔다 (행 = y, 열 = x). 이렇게 하면
``imshow(..., origin="lower")`` / ``pcolormesh(X, Y, c)`` 로 그릴 때
좌표가 자연스럽게 맞는다. 메쉬 ``X``, ``Y`` 도 같은 (ny, nx) 모양이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid2D:
    """2차원 균일 셀 중심 격자.

    Parameters
    ----------
    x_min, x_max, y_min, y_max : float
        도메인 경계 (셀 바깥쪽 face).
    nx, ny : int
        x, y 방향 셀 개수.
    periodic : bool
        주기경계 여부 (양 방향 공통).
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    nx: int
    ny: int
    periodic: bool = True

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError(
                f"nx, ny는 1 이상이어야 한다. 현재 nx={self.nx}, ny={self.ny}"
            )
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("x_max>x_min, y_max>y_min 이어야 한다.")
        self.dx: float = (self.x_max - self.x_min) / self.nx
        self.dy: float = (self.y_max - self.y_min) / self.ny
        # 셀 중심 좌표 (1D)
        self.x: np.ndarray = self.x_min + (np.arange(self.nx) + 0.5) * self.dx
        self.y: np.ndarray = self.y_min + (np.arange(self.ny) + 0.5) * self.dy
        # 셀 중심 메쉬 (ny, nx)
        self.X: np.ndarray
        self.Y: np.ndarray
        self.X, self.Y = np.meshgrid(self.x, self.y)

    @property
    def shape(self) -> tuple[int, int]:
        """농도장 shape (ny, nx)."""
        return (self.ny, self.nx)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """matplotlib imshow 용 (x_min, x_max, y_min, y_max)."""
        return (self.x_min, self.x_max, self.y_min, self.y_max)

    def x_faces(self) -> np.ndarray:
        """x 방향 face 좌표 (nx+1,): x_min, x_min+dx, ..., x_max."""
        return self.x_min + np.arange(self.nx + 1) * self.dx

    def y_faces(self) -> np.ndarray:
        """y 방향 face 좌표 (ny+1,)."""
        return self.y_min + np.arange(self.ny + 1) * self.dy

    def x_face_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """x-face 중심 메쉬 (ny, nx+1). 셀 사이 세로 면의 중심 좌표."""
        return np.meshgrid(self.x_faces(), self.y)

    def y_face_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """y-face 중심 메쉬 (ny+1, nx). 셀 사이 가로 면의 중심 좌표."""
        return np.meshgrid(self.x, self.y_faces())

    def courant_x(self, u: float, dt: float) -> float:
        """x 방향 Courant 수 u dt / dx."""
        return u * dt / self.dx

    def courant_y(self, v: float, dt: float) -> float:
        """y 방향 Courant 수 v dt / dy."""
        return v * dt / self.dy

    def integral(self, c: np.ndarray) -> float:
        """격자장의 적분(총 질량) ≈ sum(c) * dx * dy."""
        return float(np.sum(c) * self.dx * self.dy)
