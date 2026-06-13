"""해석해(정확해): 이동 프로파일, 가우시안 확산."""

from advection_diffusion.analytic.solutions import (
    advected_exact,
    diffusion_gaussian,
    gaussian_bump,
    sine_wave,
    square_wave,
    steady_advection_diffusion,
)

__all__ = [
    "gaussian_bump",
    "sine_wave",
    "square_wave",
    "advected_exact",
    "diffusion_gaussian",
    "steady_advection_diffusion",
]
