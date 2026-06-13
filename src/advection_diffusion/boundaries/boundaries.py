"""경계조건: ghost cell 채우기와 2차 미분(Laplacian) 계산.

셀 중심 격자에서는 도메인 양 끝에 가상의 ghost cell 을 하나씩 두고,
경계조건에 따라 그 값을 정해 주면 내부와 동일한 차분식을 쓸 수 있다.

지원하는 경계조건:

- ``"periodic"``  : 주기경계. 양 끝이 서로 감싸진다.
- ``"neumann"``   : 영-기울기(zero-gradient/zero-flux). ghost = 가장자리 셀 값.
- ``"dirichlet"`` : 경계 face 에서 값을 고정. ghost = 2*value - 가장자리 셀 값.

확산 항에 필요한 2차 미분 stencil 은 다음과 같다 (dx 는 호출 측에서 곱한다).

    (d^2 c / dx^2)_i ≈ (c_{i+1} - 2 c_i + c_{i-1}) / dx^2
"""

from __future__ import annotations

import numpy as np


def pad_ghost_1d(
    c: np.ndarray,
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
) -> np.ndarray:
    """양 끝에 ghost cell 하나씩 추가한 길이 nx+2 배열을 반환한다.

    Parameters
    ----------
    c : np.ndarray, shape (nx,)
        내부 셀 값.
    bc : {"periodic", "neumann", "dirichlet"}
        경계조건.
    left_value, right_value : float, optional
        ``bc="dirichlet"`` 일 때 좌/우 경계 face 에서의 값.

    Returns
    -------
    np.ndarray, shape (nx+2,)
        [left_ghost, *c, right_ghost].
    """
    c = np.asarray(c, dtype=float)

    if bc == "periodic":
        left_ghost = c[-1]
        right_ghost = c[0]
    elif bc == "neumann":
        # 영-기울기: ghost 를 가장자리 셀과 같게 두면 face 에서 도함수 0.
        left_ghost = c[0]
        right_ghost = c[-1]
    elif bc == "dirichlet":
        if left_value is None or right_value is None:
            raise ValueError(
                "dirichlet 경계에는 left_value, right_value 가 필요하다."
            )
        # 경계 face 는 가장자리 셀 중심과 ghost 셀 중심의 중간이므로,
        # face 값이 value 가 되도록 ghost = 2*value - edge.
        left_ghost = 2.0 * left_value - c[0]
        right_ghost = 2.0 * right_value - c[-1]
    else:
        raise ValueError(
            f"알 수 없는 bc: {bc!r}. "
            "가능한 값: 'periodic', 'neumann', 'dirichlet'"
        )

    out = np.empty(c.size + 2, dtype=float)
    out[0] = left_ghost
    out[1:-1] = c
    out[-1] = right_ghost
    return out


def laplacian_1d(
    c: np.ndarray,
    bc: str = "periodic",
    left_value: float | None = None,
    right_value: float | None = None,
) -> np.ndarray:
    """2차 미분 stencil (c_{i+1} - 2 c_i + c_{i-1}) 을 반환한다 (dx^2 미포함).

    경계는 ``pad_ghost_1d`` 로 채운다. 반환 길이는 입력과 같은 nx.
    """
    padded = pad_ghost_1d(c, bc, left_value=left_value, right_value=right_value)
    return padded[2:] - 2.0 * padded[1:-1] + padded[:-2]
