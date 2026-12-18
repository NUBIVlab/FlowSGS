"""Forward operator for non-blind deblurring."""

from typing import Dict

import numpy as np
import torch
from torch.fft import fft2, fftshift, ifft2, ifftshift
from torch.nn import functional as F

from utils.motionblur import *
from utils.torch import *

from . import BaseOperator


class SuperResolution(BaseOperator):
    def __init__(self, factor: int=4, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        factor = float(factor)
        if not factor.is_integer():
            raise ValueError(f'Super-resolution factor must be a whole number, got {factor}.')
        self.factor = int(factor)
        
    @staticmethod
    def downsample(img: torch.Tensor, factor: int=4) -> torch.Tensor:
        """2D convolution of two images."""
        if img.ndim == 3:
            img = img.unsqueeze(0)
        # return F.interpolate(img, scale_factor=1/factor, mode='bilinear', align_corners=False).squeeze(0)
        return F.avg_pool2d(img, kernel_size=factor, stride=factor).squeeze(0)
    
    @staticmethod
    def upsample(img: torch.Tensor, factor: int=4) -> torch.Tensor:
        if img.ndim == 3:
            img = img.unsqueeze(0)
        return F.interpolate(img, scale_factor=factor, mode='bilinear', align_corners=False).squeeze(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x, self.factor)
    
    def transpose(self, y: torch.Tensor) -> torch.Tensor:
        return self.upsample(y, self.factor)
    
    def _block_mean(self, v: torch.Tensor) -> torch.Tensor:
        """Orthogonal projector `P` onto block-constant images: average each block, replicate."""
        f = int(self.factor)
        return torch.repeat_interleave(
            torch.repeat_interleave(F.avg_pool2d(v, f, f), f, dim=-1), f, dim=-2)

    def _adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """True adjoint of the block average, `A^T y [i] = y[block(i)] / f^2`.

            Not `transpose`: that upsamples bilinearly, which is the `bilinear` initialization
            in `datasets.test_dataset.SuperResolutionDataset`, not the adjoint of `forward`.
        """
        f = int(self.factor)
        return torch.repeat_interleave(
            torch.repeat_interleave(y, f, dim=-1), f, dim=-2) / f ** 2

    def proximal_generator(self, x, y, sigma, rho):
        """Exact sample from the likelihood step, the closed-form alternative to Langevin.

            Draws `z ~ p(z | x, y) \propto exp[-||A(unnormalize(z)) - y||^2 / (2 sigma^2)
            - ||z - x||^2 / (2 rho^2)]`, the same density `LangevinDynamics.sample` targets
            through `gradient` -- so `unnorm_scale` must appear here too (see `gradient`).

            `forward` averages non-overlapping f x f blocks, so `A A^T = I / f^2` and
            `A^T A = P / f^2` with `P` the block-mean orthogonal projector. The precision

                Lambda = (s^2/sigma^2) A^T A + I/rho^2 = a P + b (I - P)

            therefore has just two eigenvalues, `a` on block-constant images and `b = 1/rho^2`
            on the within-block detail. Both the inverse and its square root are closed form,
            so the draw needs no linear solve and no perturbation trick -- one pooling and one
            replication. The measurement constrains only the block means; within-block detail
            is unconstrained and retains the anchor's variance `rho^2` exactly.

            This exactness relies on `downsample` being an average pool. The bilinear
            alternative commented out there makes `A^T A` block-Toeplitz rather than a scaled
            projector, and would need a conjugate-gradient solve instead.

            Parameters:
                x (torch.Tensor): anchor, model space, shape (batch_size, ...).
                y (torch.Tensor): observation, low-resolution, broadcastable to the batch.
                sigma (float): likelihood noise scale (`tau` in `lgvd_config`).
                rho (float): current annealing coupling.
            Returns:
                torch.Tensor: exact posterior draw, same shape as `x`.
        """
        s, shift, f = self.unnorm_scale, self.unnorm_shift, int(self.factor)

        # A(unnormalize(z)) = s * A z + s * shift, since a block average maps ones to ones.
        y_t = (y.to(x.device) - s * shift) / s
        rhs = (s ** 2 / sigma ** 2) * self._adjoint(y_t) + x / rho ** 2

        a = s ** 2 / (sigma ** 2 * f ** 2) + 1.0 / rho ** 2
        b = 1.0 / rho ** 2

        rhs_p = self._block_mean(rhs)
        mu = rhs_p / a + (rhs - rhs_p) / b
        eps = torch.randn_like(x)
        eps_p = self._block_mean(eps)
        return mu + eps_p / a ** 0.5 + (eps - eps_p) / b ** 0.5

    def load_parameters(self, data: Dict):
        pass
        
    def get_scale(self, y: torch.Tensor) -> torch.Tensor:
        return torch.ones(1, device=y.device)