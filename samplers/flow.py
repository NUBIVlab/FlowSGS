"""
    Flow matching sampler for reverse SDE or PF-ODE.
"""

from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm

from interpolants import *

from . import BaseSampler


class StochasticInterpolantSampler:
    """Reverse ODE/SDE sampler using stochastic interpolants.

    ODE:  dx = v(x, t) dt
    SDE:  dx = [v(x,t) - 0.5 * w(t)^2 * s(x,t)] dt + w(t) dW

    Integrates from t=1-eps (noise) to t=eps (data).
    Score s is derived analytically from velocity v via the interpolant.
    """
    def __init__(self, interpolant):
        super().__init__()
        self.interpolant = interpolant
        self.num_steps = interpolant.num_steps

    def sample(self, model, x_start, SDE=False, rho: float=None, correct_timestep=True, verbose=False, **kwargs):
        """Reverse integrate from t=1-eps to t=eps using Euler (ODE) or Euler-Maruyama (SDE)."""
        eps = self.interpolant.epsilon_t
        dt = -(1.0 - 2 * eps) / self.num_steps
        ts = torch.linspace(1.0 - eps, eps, self.num_steps + 1, device=x_start.device)
        
        if rho is None: # Sampling from scratch.
            i_start = 0
            x = x_start
        else: # Sampling from a specific noise level rho.
            t_start = self.interpolant.t_from_rho(rho)
            # t_start = SBDMVPInterpolant().t_from_rho(rho)
            i_start = torch.abs(ts - t_start).argmin().item()
            if correct_timestep:
                i_start = min(i_start, self.num_steps - 1) # At least run one flow step.
                ts[i_start] = t_start # Ensure the starting timestep is exactly matched with target rho.
            x = x_start * self.interpolant.alpha(t_start)

        pbar = tqdm(range(i_start, self.num_steps), desc='Flow') if verbose else range(i_start, self.num_steps)
        for i in pbar:
            t_val = ts[i]
            dt = ts[i+1] - ts[i]
            t = torch.full([x.shape[0], 1, 1, 1], t_val, device=x.device)
            sigma_t = self.interpolant.sigma(t)
            with torch.no_grad():
                v = model(x, sigma_t.flatten())

            if SDE:
                s = self.interpolant.score_from_velocity(v, x, t)
                w = self.interpolant.wt(t_val)
                drift = v - 0.5 * w ** 2 * s
                noise = torch.randn_like(x)
                x = x + drift * dt + w * ((-dt) ** 0.5) * noise
            else:
                x = x + v * dt

        return x


class FlowSampler(BaseSampler):
    """Flow matching sampler for unconditional generation.

    Wraps a trained velocity model with StochasticInterpolantSampler
    for ODE or SDE sampling.
    """
    def __init__(self, img_shape, model, forward_operator=None, interpolant_config=None, sde=False, device='cuda', **kwargs):
        super(FlowSampler, self).__init__(img_shape, model, forward_operator, device=device, **kwargs)
        self.model.eval().requires_grad_(False)
        self.interpolant = get_interpolant(**interpolant_config)
        self.stochastic_interpolant_sampler = StochasticInterpolantSampler(self.interpolant)
        self.sde = sde

    def __call__(self, measurement=None, num_samples=1, verbose=True, **kwargs):
        x_start = torch.randn(num_samples, *self.img_shape, device=self.device)
        x = self.stochastic_interpolant_sampler.sample(self.model, x_start, SDE=self.sde, verbose=verbose)
        return {'samples': x}