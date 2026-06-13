"""2차원 해석적 속도장.

격자 위 이류를 풀려면 각 위치에서의 속도 (u, v) 가 필요하다. 이 모듈은
세 가지 표준 속도장을 제공한다.

- :func:`uniform`             — 균일(평행) 흐름. 가장 단순한 검증용.
- :func:`solid_body_rotation` — 강체 회전. 패치를 회전시키며 이류 정확도를 본다.
- :func:`double_gyre`         — 두 개의 소용돌이 (Shadden et al. 2005).

모든 함수는 좌표 메쉬 ``X, Y`` (같은 shape) 를 받아 같은 shape 의 두 성분
``(U, V)`` 를 돌려준다. 솔버는 셀 중심 또는 face 중심 메쉬를 넘겨 호출한다.

double-gyre 는 자매 프로젝트 ``particle-tracking-lab`` 의 라그랑지안 속도장과
**같은 식**이다. Stage 5 에서 같은 속도장을 오일러리안(격자)과 라그랑지안(입자)
양쪽으로 풀어 비교한다.
"""

from __future__ import annotations

import numpy as np

# double-gyre 표준 도메인: ((xmin, xmax), (ymin, ymax))
DOUBLE_GYRE_DOMAIN = ((0.0, 2.0), (0.0, 1.0))

# double-gyre 시간의존 흔들림의 기본 각진동수 (주기 10)
DEFAULT_OMEGA = 2.0 * np.pi / 10.0


def uniform(
    X: np.ndarray,
    Y: np.ndarray,
    t: float = 0.0,
    u0: float = 1.0,
    v0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """균일(평행) 속도장 (u0, v0). 위치·시간에 무관하다."""
    X = np.asarray(X, dtype=float)
    return np.full_like(X, u0), np.full_like(X, v0)


def solid_body_rotation(
    X: np.ndarray,
    Y: np.ndarray,
    t: float = 0.0,
    omega: float = 1.0,
    xc: float = 0.5,
    yc: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """강체 회전 속도장 (중심 (xc, yc), 각속도 omega).

        u = -omega (y - yc)
        v =  omega (x - xc)

    발산이 0이라(비압축) 면적/질량을 보존하며, 한 점을 중심으로 모든 것이
    같은 각속도로 회전한다. 회전장에서의 수치확산(패치 번짐)을 보는 표준 예다.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    u = -omega * (Y - yc)
    v = omega * (X - xc)
    return u, v


def double_gyre(
    X: np.ndarray,
    Y: np.ndarray,
    t: float = 0.0,
    A: float = 0.1,
    epsilon: float = 0.25,
    omega: float = DEFAULT_OMEGA,
) -> tuple[np.ndarray, np.ndarray]:
    """시간의존 double-gyre 속도장 (Shadden et al. 2005).

    도메인은 x in [0, 2], y in [0, 1]. streamfunction 은

        f(x, t)    = a(t) x^2 + b(t) x,
        a(t) = epsilon sin(omega t),  b(t) = 1 - 2 epsilon sin(omega t)
        psi(x, y, t) = A sin(pi f) sin(pi y)

    속도장(비발산)은

        u = -d psi/dy = -pi A sin(pi f) cos(pi y)
        v =  d psi/dx =  pi A cos(pi f) sin(pi y) (df/dx),   df/dx = 2 a x + b

    epsilon = 0 이면 시간에 무관한 정상상태 double-gyre 가 된다. 모든 벽에서
    법선속도가 0이라 닫힌 도메인에서 질량이 보존된다.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    a = epsilon * np.sin(omega * t)
    b = 1.0 - 2.0 * epsilon * np.sin(omega * t)
    f = a * X**2 + b * X
    dfdx = 2.0 * a * X + b
    u = -np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * Y)
    v = np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * Y) * dfdx
    return u, v


def double_gyre_streamfunction(
    X: np.ndarray,
    Y: np.ndarray,
    t: float = 0.0,
    A: float = 0.1,
    epsilon: float = 0.25,
    omega: float = DEFAULT_OMEGA,
) -> np.ndarray:
    """double-gyre streamfunction psi(x, y, t). 유선(streamline) 시각화용."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    a = epsilon * np.sin(omega * t)
    b = 1.0 - 2.0 * epsilon * np.sin(omega * t)
    f = a * X**2 + b * X
    return A * np.sin(np.pi * f) * np.sin(np.pi * Y)
