"""시간적분 솔버 (이류-확산 결합, 1D/2D)."""

from advection_diffusion.solvers.solver1d import (
    integrate_advection_diffusion_1d,
    integrate_advection_diffusion_strang_1d,
)
from advection_diffusion.solvers.solver2d import (
    integrate_advection_diffusion_2d,
    laplacian_2d,
)

__all__ = [
    "integrate_advection_diffusion_1d",
    "integrate_advection_diffusion_strang_1d",
    "integrate_advection_diffusion_2d",
    "laplacian_2d",
]
