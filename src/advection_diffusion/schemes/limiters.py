"""TVD flux limiter 함수들.

고차(2차) 이류 스킴은 정확하지만 가파른 곳에서 진동(over/undershoot)한다.
1차 풍상은 진동이 없지만 확산적이다. **flux limiter** 는 매끈한 곳에서는
고차로, 가파른 곳에서는 1차 풍상으로 매끄럽게 전환해 **단조성(TVD)** 을
유지하면서 정확도를 높인다.

limiter φ(r) 는 인접 기울기 비

    r_i = (c_i - c_{i-1}) / (c_{i+1} - c_i)     (u > 0 기준)

의 함수다. 대표적 한계점:

    φ = 0  →  1차 풍상(upwind)
    φ = 1  →  Lax-Wendroff

Sweby (1984) 의 TVD 영역은 다음을 만족하는 φ(r) 이다.

    0 <= φ(r) <= min(2r, 2),   r > 0 ;   φ(r) = 0,  r <= 0

여기서는 minmod / superbee / van Leer / MC(monotonized central) 를 제공한다.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def minmod(r: np.ndarray) -> np.ndarray:
    """minmod limiter: φ(r) = max(0, min(1, r)). 가장 확산적(보수적)."""
    r = np.asarray(r, dtype=float)
    return np.maximum(0.0, np.minimum(1.0, r))


def superbee(r: np.ndarray) -> np.ndarray:
    """superbee limiter: φ(r) = max(0, min(2r, 1), min(r, 2)). 가장 압축적."""
    r = np.asarray(r, dtype=float)
    return np.maximum.reduce(
        [np.zeros_like(r), np.minimum(2.0 * r, 1.0), np.minimum(r, 2.0)]
    )


def van_leer(r: np.ndarray) -> np.ndarray:
    """van Leer limiter: φ(r) = (r + |r|) / (1 + |r|). 매끄럽고 균형 잡힘."""
    r = np.asarray(r, dtype=float)
    return (r + np.abs(r)) / (1.0 + np.abs(r))


def mc(r: np.ndarray) -> np.ndarray:
    """MC(monotonized central) limiter: φ(r) = max(0, min(2r, (1+r)/2, 2))."""
    r = np.asarray(r, dtype=float)
    return np.maximum(
        0.0, np.minimum.reduce([2.0 * r, 0.5 * (1.0 + r), 2.0 * np.ones_like(r)])
    )


def upwind_limiter(r: np.ndarray) -> np.ndarray:
    """φ = 0: 항상 1차 풍상."""
    return np.zeros_like(np.asarray(r, dtype=float))


def lax_wendroff_limiter(r: np.ndarray) -> np.ndarray:
    """φ = 1: 항상 Lax-Wendroff (limiter 없음)."""
    return np.ones_like(np.asarray(r, dtype=float))


#: 이름 -> limiter 함수 매핑
LIMITERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "upwind": upwind_limiter,
    "lax_wendroff": lax_wendroff_limiter,
    "minmod": minmod,
    "superbee": superbee,
    "van_leer": van_leer,
    "mc": mc,
}


def get_limiter(name: str) -> Callable[[np.ndarray], np.ndarray]:
    """이름으로 limiter 함수를 가져온다."""
    if name not in LIMITERS:
        raise ValueError(
            f"알 수 없는 limiter: {name!r}. 가능한 값: {list(LIMITERS)}"
        )
    return LIMITERS[name]
