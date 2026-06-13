"""경계조건 처리 (ghost cell, Laplacian)."""

from advection_diffusion.boundaries.boundaries import (
    laplacian_1d,
    pad_ghost_1d,
)

__all__ = ["pad_ghost_1d", "laplacian_1d"]
