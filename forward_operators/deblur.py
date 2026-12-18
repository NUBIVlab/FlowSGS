"""Forward operator for non-blind deblurring."""

from typing import Dict

import numpy as np
import torch
from torch.fft import fft2, fftshift, ifft2, ifftshift
from torch.nn import functional as F

from utils.motionblur import *
from utils.torch import *

from . import BaseOperator


class Deblur(BaseOperator):
    def __init__(self, psf: torch.Tensor=None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.psf = psf
        
    @staticmethod
    def convolve(img: torch.Tensor, psf: torch.Tensor, mode: str='fft', double_pad: bool=False) -> torch.Tensor:
        """2D convolution of two images."""
        if mode == 'fft':
            if double_pad:
                img, psf = pad_double(img), pad_double(psf)
                return crop_half(fftshift(ifft2(fft2(ifftshift(img, dim=(-2,-1))) * fft2(ifftshift(psf, dim=(-2,-1)))), dim=(-2,-1)).real)
            else:
                return fftshift(ifft2(fft2(ifftshift(img, dim=(-2,-1))) * fft2(ifftshift(psf, dim=(-2,-1)))), dim=(-2,-1)).real
        elif mode == 'conv':
            squeeze = img.ndim == 3
            img = img.unsqueeze(0) if squeeze else img
            c, (kh, kw) = img.shape[-3], psf.shape[-2:]
            w = torch.flip(psf, (-2, -1)).to(img).reshape(-1, 1, kh, kw).expand(c, -1, -1, -1)
            img = F.pad(img, (kw - 1 - kw // 2, kw // 2, kh - 1 - kh // 2, kh // 2), mode='circular')
            out = F.conv2d(img, w.contiguous(), groups=c)
            return out.squeeze(0) if squeeze else out
        else:
            raise ValueError(f'Invalid convolution mode: {mode}')
    
    @staticmethod
    def get_gaussian_kernel(shape: tuple, sigma: float) -> torch.Tensor:
        """Generate a 2D Gaussian kernel.

        Args:
            size (`int`): Kernel size.
            sigma (`float`): Standard deviation.

        Returns:
            `torch.Tensor`: Gaussian kernel.
        """
        x = torch.linspace(-shape[0]//2+1/2, shape[0]//2-1/2, shape[0])
        y = torch.linspace(-shape[1]//2+1/2, shape[1]//2-1/2, shape[1])
        X, Y = torch.meshgrid(x, y, indexing='xy')
        kernel = torch.exp(-(X**2 + Y**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, shape[0], shape[1])
        return kernel
    
    @staticmethod
    def get_motion_kernel(shape: tuple, intensity: float) -> torch.Tensor:
        """Generate a 2D motion kernel.

        Args:
            size (`int`): Kernel size.
            intensity (`float`): Intensity.
        """
        psf = Kernel(size=(shape[-2]//4, shape[-1]//4), intensity=intensity).kernelMatrix
        psf = torch.from_numpy(psf).view(1, psf.shape[-2], psf.shape[-1])
        psf = F.pad(psf, (3*shape[-2]//8, 3*shape[-1]//8, 3*shape[-2]//8, 3*shape[-1]//8), mode='constant', value=0)
        psf /= psf.sum()
        return psf
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convolve(x, self.psf)
    
    def transpose(self, y: torch.Tensor) -> torch.Tensor:
        return fftshift(ifft2(torch.conj(fft2(self.psf)) * fft2(y)).real, dim=(-2,-1))
    
    def proximal_generator(self, x, y, sigma, rho):
        """Exact sample from the likelihood step, the closed-form alternative to Langevin.

            Draws `z ~ p(z | x, y) \propto exp[-||A(unnormalize(z)) - y||^2 / (2 sigma^2)
            - ||z - x||^2 / (2 rho^2)]`, the same density `LangevinDynamics.sample` targets
            through `gradient` -- so `unnorm_scale` must appear here too (see `gradient`);
            omitting it would rescale data fidelity relative to the Langevin arm and make the
            two incomparable.

            `forward` is a circular convolution wrapped in shifts, `A = unsh . C_p . sh` with
            `p = ifftshift(psf)`. The shifts are permutations, so in shifted coordinates the
            precision `s^2/sigma^2 A^T A + I/rho^2` is diagonal in the Fourier domain with
            `s^2 |P|^2 / sigma^2 + 1/rho^2`, and the draw is exact at the cost of three
            transforms. `P = fft2(p)` is the eigenvalue of `C_p` in the unitary basis, so it
            keeps the default (backward) normalization while the data transforms use 'ortho'.

            Sampling uses perturbation-optimization (Matheron's rule): perturb the measurement
            and the anchor, then solve, which yields an exact draw without forming a square root.

            Parameters:
                x (torch.Tensor): anchor, model space, shape (batch_size, ...).
                y (torch.Tensor): observation, shape (1, ...).
                sigma (float): likelihood noise scale (`tau` in `lgvd_config`).
                rho (float): current annealing coupling.
            Returns:
                torch.Tensor: exact posterior draw, same shape as `x`.
        """
        s, shift = self.unnorm_scale, self.unnorm_shift
        psf = self.psf.to(device=x.device, dtype=x.dtype)
        P = fft2(ifftshift(psf, dim=(-2, -1)))

        # A(unnormalize(z)) = s * A(z) + c, so shift the observation into the model-space problem.
        c = s * shift * self.forward(torch.ones_like(x[:1]))
        y_t = (y.to(x.device) - c) / s

        # Perturbation-optimization; each component of y_t has variance (sigma/s)^2.
        y_p = y_t + (sigma / s) * torch.randn(*x.shape, device=x.device, dtype=x.dtype)
        x_p = x + rho * torch.randn_like(x)

        y_hat = fft2(ifftshift(y_p, dim=(-2, -1)), norm='ortho')
        x_hat = fft2(ifftshift(x_p, dim=(-2, -1)), norm='ortho')

        d = (s ** 2 / sigma ** 2) * P.abs() ** 2 + 1.0 / rho ** 2
        z_hat = ((s ** 2 / sigma ** 2) * torch.conj(P) * y_hat + x_hat / rho ** 2) / d
        return fftshift(ifft2(z_hat, norm='ortho'), dim=(-2, -1)).real

    def load_parameters(self, data: Dict):
        self.psf = data['psf'].to(self.device)
        
    def get_scale(self, y: torch.Tensor) -> torch.Tensor:
        return torch.ones(1, device=y.device)