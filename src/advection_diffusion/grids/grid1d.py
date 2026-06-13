"""1차원 셀 중심(cell-centered) 균일 격자.

이류-확산을 유한차분/유한체적으로 풀 때 가장 단순한 격자다.
셀 중심을 쓰는 이유:

- 주기경계에서 끝점이 중복되지 않아 `np.roll` 로 깔끔하게 감싸진다.
- 유한체적(finite-volume) 관점으로 질량 보존을 따지기 자연스럽다.

격자점은 다음과 같이 배치된다 (i = 0, ..., nx-1).

    x_i = x_min + (i + 0.5) * dx,    dx = (x_max - x_min) / nx

따라서 첫 셀 중심은 x_min + dx/2, 마지막 셀 중심은 x_max - dx/2 이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid1D:
    """1차원 균일 셀 중심 격자.

    Parameters
    ----------
    x_min, x_max : float
        도메인의 좌/우 경계 (셀의 바깥쪽 face 위치).
    nx : int
        셀(격자점) 개수.
    periodic : bool
        주기경계 여부. True 이면 길이 ``length`` 를 주기로 본다.
    """

    x_min: float
    x_max: float
    nx: int
    periodic: bool = True

    def __post_init__(self) -> None:
        if self.nx < 1:
            raise ValueError(f"nx는 1 이상이어야 한다. 현재 nx: {self.nx}")
        if self.x_max <= self.x_min:
            raise ValueError(
                f"x_max는 x_min보다 커야 한다. x_min={self.x_min}, x_max={self.x_max}"
            )
        self.dx: float = (self.x_max - self.x_min) / self.nx
        # 셀 중심 좌표
        self.x: np.ndarray = self.x_min + (np.arange(self.nx) + 0.5) * self.dx

    @property
    def length(self) -> float:
        """도메인 전체 길이 L = x_max - x_min."""
        return self.x_max - self.x_min

    def courant(self, u: float, dt: float) -> float:
        """Courant 수 C = u * dt / dx (부호 포함)."""
        return u * dt / self.dx

    def diffusion_number(self, K: float, dt: float) -> float:
        """확산수 d = K * dt / dx^2."""
        return K * dt / self.dx**2

    def integral(self, c: np.ndarray) -> float:
        """격자장의 적분(총 질량) ≈ sum(c) * dx."""
        return float(np.sum(c) * self.dx)
