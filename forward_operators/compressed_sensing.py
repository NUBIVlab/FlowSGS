"""Forward operator for non-blind deblurring."""

from typing import Dict

import numpy as np
import torch
from torch.fft import fft2, fftshift, ifft2, ifftshift
from torch.nn import functional as F

from utils.motionblur import *
from utils.torch import *

from . import BaseOperator


class CompressedSensing(BaseOperator):
    def __init__(self, A: torch.Tensor=None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.A = A
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N = x.shape[0], x.shape[-1]
        x_flat = x.view(B, 1, -1)
        At = torch.transpose(self.A, -1, -2)
        result = torch.matmul(x_flat, At.repeat(B, 1, 1)).view(B, N, -1)
        return result
 
    def transpose(self, y: torch.Tensor) -> torch.Tensor:
        B = y.shape[0]
        y_flat = y.view(B, 1, -1)
        result = torch.matmul(y_flat, self.A.repeat(B, 1, 1))
        return result.view(B, *self.img_shape)
    
    def proximal_generator(self, x, y, sigma, rho):
        B = x.shape[0]
        # Squeeze any leading DataLoader batch dim so A is always (M, n).
        A = self.A.reshape(-1, self.A.shape[-1])
        M = A.shape[0]

        x_flat = x.view(B, -1)                           # (B, n)
        # y is a single measurement (1, ...); broadcast to all B samples.
        y_flat = y.reshape(1, -1).expand(B, -1)          # (B, M)

        # Perturbation-optimization: perturb y and x, then compute the MAP.
        # The resulting z* ~ N(m(x), Lambda^{-1}) exactly (Matheron's rule).
        y_tilde = y_flat + sigma * torch.randn(B, M, device=x.device, dtype=x.dtype)
        x_tilde = x_flat + rho   * torch.randn_like(x_flat)

        # rhs = A^T Sigma^{-1} y_tilde + (1/rho^2) x_tilde,  shape (B, n)
        # y_tilde @ A  ==  (B, M) @ (M, n) = (B, n)  i.e. A^T applied row-wise
        rhs = y_tilde @ A / sigma**2 + x_tilde / rho**2

        # Apply Lambda^{-1} = rho^2 I - rho^4 A^T (sigma^2 I + rho^2 A A^T)^{-1} A
        # via an M×M linear solve (Woodbury identity).
        kernel = sigma**2 * torch.eye(M, device=x.device, dtype=x.dtype) \
                 + rho**2 * (A @ A.T)                    # (M, M)
        A_rhs = rhs @ A.T                                # (B, M)
        v = torch.linalg.solve(kernel, A_rhs.T).T        # (B, M)

        z_star = rho**2 * rhs - rho**4 * (v @ A)        # (B, n)
        return z_star.view(B, *self.img_shape)

    def load_parameters(self, data: Dict):
        self.A = data['matrix'].to(self.device)
        self.img_shape = data['gt'].shape[1:]
        
    def get_scale(self, y: torch.Tensor) -> torch.Tensor:
        return torch.ones(1, device=y.device)