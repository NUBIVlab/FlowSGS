"""
    MPC-Flow: Solving Inverse Problems with Flow-based Models via Model Predictive Control.
    Adapted from https://github.com/alexdenker/MPCFlow/blob/main/FLUX2/flux2/mpc.py (RHC, K = 1) and
    https://github.com/alexdenker/MPCFlow/blob/main/2DHexagon/mpc_receding_horizon.py (RHC, K > 1).
    Official implementation: https://github.com/alexdenker/MPCFlow.

    Variants (Webber et al., arXiv 2601.23231, Sec. 3), in this codebase's time convention
    (t = 1 noise, t = 0 data, so the remaining horizon at time t is t itself):

    - `rhc` (Algorithms 1 and 3): receding horizon over the whole remaining interval [t, 0], split
      into `horizon_steps` = K Euler sub-steps of length t / K, each with its own control. The data
      loss is evaluated at the end of the controlled rollout, x_K at t = 0, and only the first
      control is applied. K = 1 needs no gradient through the network (the rollout is the single
      jump x - t v + u); K > 1 backpropagates through K - 1 network evaluations.
    - `dt` (Algorithm 2): the horizon is one outer step [t, t_next]. The data loss is the value
      surrogate Phi_MPC(x', t_next) = Phi(x' - t_next v(x', t_next)) at the controlled next state
      x' = x - (t - t_next) v + u, so every inner iteration backpropagates through one network call.

    Controls are optimized as displacements in image space (the shift each sub-step adds to x),
    so `lr` has the same meaning in every variant. Control energy, per sub-step k of length h_k:

    - `flux2`: rho * (1 - t) * sum_k ||u_k||^2, the weighting of the released FLUX.2 code.
    - `paper`: rho * sum_k ||u_k||^2 / h_k, i.e. rho * int ||velocity control||^2 dt as in the
      paper's objectives (rho plays the role of 1 / lambda).
"""

from typing import *

import torch
import tqdm

from interpolants import get_interpolant

from . import BaseSampler


class MPCFlow(BaseSampler):
    def __init__(self, img_shape, model, forward_operator, interpolant_config, inner_its, lr, rho,
                 variant='rhc', horizon_steps=1, energy='flux2', batch_size=None, **kwargs):
        super().__init__(img_shape, model, forward_operator, **kwargs)
        self.batch_size = batch_size
        self.inner_its = inner_its
        self.lr = lr
        self.rho = rho
        self.variant = variant
        self.horizon_steps = horizon_steps
        self.energy = energy
        self.interpolant = get_interpolant(**interpolant_config)
        # x0t = x - t * v and the Euler rollouts hold for alpha_t = 1 - t, sigma_t = t only, as in
        # the reference (FLUX.2 is a rectified flow).
        if interpolant_config.schedule != 'linear':
            raise ValueError(f'MPC-Flow supports the linear schedule only, got {interpolant_config.schedule}.')
        if variant not in ('rhc', 'dt'):
            raise ValueError(f'Unknown MPC-Flow variant {variant}; expected rhc or dt.')
        if energy not in ('flux2', 'paper'):
            raise ValueError(f'Unknown MPC-Flow energy {energy}; expected flux2 or paper.')
        if variant == 'dt' and horizon_steps != 1:
            raise ValueError('horizon_steps applies to the rhc variant only; set it to 1 for dt.')
        if horizon_steps < 1:
            raise ValueError(f'horizon_steps must be at least 1, got {horizon_steps}.')

    def value_loss(self, x0, measurement: torch.Tensor) -> torch.Tensor:
        """Per-sample mean squared error between A(x0) and the measurement.

            A mean, like the `F.mse_loss` rewards of the reference code, so `rho` is on their scale.
            The residual is reshaped by batch rather than taken from `forward_operator.loss`: the
            compressed-sensing forward returns (B, N, M/N) against a (1, 1, N, M/N) measurement, so the
            operator's loss broadcasts to a single sum over the batch, which would weight the data
            term num_samples times against rho. Every other operator is unchanged by this.
        """
        residual = self.forward_operator.forward(self.forward_operator.unnormalize(x0)) - measurement
        return residual.square().reshape(x0.shape[0], -1).sum(dim=1) / measurement[0].numel()

    def energy_weight(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Weight of the per-sample control energy sum_k ||u_k||^2 over sub-steps of length h."""
        return 1.0 - t if self.energy == 'flux2' else 1.0 / h

    def rollout(self, x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Controlled Euler rollout from (x, t) to t = 0 in K = len(u) sub-steps; returns x at t = 0.

            The first velocity is precomputed (it does not depend on u); the later ones are taken
            with gradient, so K > 1 backpropagates through the network.
        """
        K = u.shape[0]
        h = t / K
        for k in range(K):
            if k > 0:
                v = self.model(x, torch.full((x.shape[0],), t - k * h, device=x.device))
            x = x - h * v + u[k]
        return x

    @torch.enable_grad()
    def control(self, x: torch.Tensor, v: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor,
                measurement: torch.Tensor, u_init: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optimal displacement controls (K, B, ...) for the current step (the `MPC` method of the reference)."""
        u = u_init.clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=self.lr)
        h = t / self.horizon_steps if self.variant == 'rhc' else t - t_next
        weight = self.energy_weight(t, h)
        for _ in range(self.inner_its):
            opt.zero_grad(set_to_none=True)
            if self.variant == 'rhc':
                x0 = self.rollout(x, v, t, u)
            else:
                x_next = x - (t - t_next) * v + u[0]
                v_next = self.model(x_next, torch.full((x.shape[0],), t_next, device=x.device))
                x0 = x_next - t_next * v_next
            value_loss = self.value_loss(x0, measurement)
            # Samples are independent: Adam is elementwise and each term involves one sample only.
            control_loss = u.square().flatten(start_dim=2).sum(dim=2).sum(dim=0)
            loss = (value_loss + self.rho * weight * control_loss).sum()
            # Gradient w.r.t. the controls only, so no parameter gradients accumulate in the network.
            u.grad = torch.autograd.grad(loss, u)[0]
            opt.step()
        return u.detach(), value_loss.detach()

    def __call__(self, num_samples: int, measurement: torch.Tensor, verbose: bool = True, **kwargs):
        # Samples are independent (the control problem is per sample and Adam is elementwise), so
        # chunking only bounds memory, which the variants that backpropagate through the network need.
        if self.batch_size is not None and num_samples > self.batch_size:
            sizes = [self.batch_size] * (num_samples // self.batch_size) + [num_samples % self.batch_size]
            samples = [self.sample(n, measurement, verbose) for n in sizes if n > 0]
            return {'samples': torch.cat(samples)}
        return {'samples': self.sample(num_samples, measurement, verbose)}

    def sample(self, num_samples: int, measurement: torch.Tensor, verbose: bool) -> torch.Tensor:
        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        eps = self.interpolant.epsilon_t
        ts = torch.linspace(1.0 - eps, eps, self.interpolant.num_steps + 1, device=self.device)
        u = torch.zeros(self.horizon_steps, *x.shape, device=self.device)

        pbar = tqdm.trange(self.interpolant.num_steps) if verbose else range(self.interpolant.num_steps)
        for i in pbar:
            t, t_next = ts[i], ts[i + 1]
            with torch.no_grad():
                v = self.model(x, torch.full((num_samples,), t, device=x.device))

            u, value_loss = self.control(x, v, t, t_next, measurement, u)
            # Apply only the first control over [t, t_next] as a velocity control (Algorithm 1:
            # x <- x + dt (v + u_0)). Under rhc it was optimized as the shift of a sub-step of length
            # t / K, so its velocity is u_0 K / t; for K = 1 this is the reference's v <- v - u / t.
            h = t / self.horizon_steps if self.variant == 'rhc' else t - t_next
            v = v - u[0] / h
            x = x + (t_next - t) * v

            # Warm start (2DHexagon/mpc_receding_horizon.py): shift the remaining controls by one and
            # append zero. They are displacements over sub-steps of length t / K, which shrink to
            # t_next / K, so rescale to keep the velocity control. K = 1 and dt restart from zero.
            u = torch.cat([u[1:] * (t_next / t), torch.zeros_like(u[:1])]) if self.variant == 'rhc' else torch.zeros_like(u)

            if verbose:
                pbar.set_description(f'[MPC-Flow] Avg. MSE: {value_loss.mean().cpu().item():.5e}')

        return x
