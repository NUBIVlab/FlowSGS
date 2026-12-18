"""
    FlowSGS.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
import tqdm

from interpolants import *

from . import BaseSampler
from .flow import StochasticInterpolantSampler
from .langevin_dynamics import LangevinDynamics
from .scheduler import get_exponential_decay_scheduler


class FlowSGS(BaseSampler):
    """Split Gibbs sampler with a stochastic interpolant prior.

    Two variable splitting modes are supported: 'sp' (split) and 'spa' (split-and-augment).
    """
    def __init__(self, img_shape, model, forward_operator, annealing_scheduler_config, interpolant_config, lgvd_config,
                 mode='sp', sde=True, correct_timestep=True, prior_step='flow',
                 accelerate=None, acc_model=None, acc_steps=1, acc_rho_min=None, **kwargs):
        super(FlowSGS, self).__init__(img_shape, model, forward_operator, **kwargs)

        self.mode = mode.lower()
        if self.mode not in ['sp', 'spa']:
            raise NotImplementedError(f'Unsupported splitting mode: {mode}.')

        self.prior_step = prior_step.lower()
        if self.prior_step not in ['flow', 'mfm', 'mf']:
            raise NotImplementedError(f'Unsupported prior step: {prior_step}.')
        if self.prior_step in ['mfm', 'mf']:
            expected = {'mfm': 'linear-mfm_ncsnpp_256', 'mf': 'linear-mf_ncsnpp_256'}
            if not hasattr(type(model), 'FLOW_INIT_MODULES'):
                raise TypeError(
                    f"prior_step='{self.prior_step}' needs a flow map (e.g. "
                    f"model={expected[self.prior_step]}), got {type(model).__name__}, which "
                    'predicts an instantaneous velocity rather than a flow map.'
                )
            
            conditional = hasattr(model, 'map_cond')
            if conditional != (self.prior_step == 'mfm'):
                raise TypeError(
                    f"prior_step='{self.prior_step}' expects "
                    f"{'a conditional Meta Flow Map' if self.prior_step == 'mfm' else 'a deterministic Mean Flow map'}, "
                    f'but {type(model).__name__} is '
                    f"{'conditional' if conditional else 'deterministic'}. Use "
                    f'model={expected[self.prior_step]}.'
                )

        self.annealing_rhos = get_exponential_decay_scheduler(annealing_scheduler_config.num_steps, **annealing_scheduler_config.rho)
        if self.mode == 'spa':
            self.annealing_alphas = get_exponential_decay_scheduler(annealing_scheduler_config.num_steps, **annealing_scheduler_config.alpha)
        else:
            self.annealing_alphas = None

        self.interpolant = get_interpolant(**interpolant_config)

        # Hybrid acceleration. 
        self.accelerate = None if accelerate is None else accelerate.lower()
        self.acc_model = None
        if self.accelerate is not None:
            if self.accelerate not in ('mf', 'mfm'):
                raise ValueError(f"accelerate must be null, 'mf' or 'mfm', got {accelerate!r}.")
            if self.prior_step != 'flow':
                raise ValueError(
                    f"accelerate='{self.accelerate}' needs prior_step='flow' (it accelerates the "
                    f"flow prior), got prior_step='{self.prior_step}'."
                )
            if acc_model is None:
                raise ValueError(
                    f"accelerate='{self.accelerate}' needs `acc_model`; set `acc_model` in "
                    'sample.yaml to the flow-map config to use while rho anneals.'
                )
            if hasattr(acc_model, 'map_cond') != (self.accelerate == 'mfm'):
                raise TypeError(
                    f"accelerate='{self.accelerate}' expects "
                    f"{'a conditional Meta Flow Map' if self.accelerate == 'mfm' else 'a deterministic Mean Flow map'}, "
                    f'but acc_model is {type(acc_model).__name__}.'
                )
            if int(acc_steps) < 1:
                raise ValueError(f'acc_steps must be >= 1, got {acc_steps}.')
            self.acc_model = acc_model.eval().requires_grad_(False)
        self.acc_steps = int(acc_steps)
        # The map stands in for the integration while rho > acc_rho_min; the flow prior takes
        # over below it. null keeps the switch at rho_min, i.e. the map covers the whole anneal.
        self.rho_floor = float(annealing_scheduler_config.rho.min)
        if acc_rho_min is not None and acc_rho_min is not False:
            if self.accelerate is None:
                raise ValueError(f'acc_rho_min={acc_rho_min} only applies with accelerate=mf|mfm.')
            if float(acc_rho_min) < 0:
                raise ValueError(f'acc_rho_min must be >= 0, got {acc_rho_min}.')
            self.acc_rho_min = float(acc_rho_min)
        else:
            self.acc_rho_min = self.rho_floor

        self.lgvd = LangevinDynamics(**lgvd_config)
        self.reverse_sampler = StochasticInterpolantSampler(self.interpolant)
        self.lgvd_config = lgvd_config
        self.sde = sde
        self.correct_timestep = correct_timestep


    def mfm_prior_step(self, x_start: torch.Tensor, rho: float, model=None, num_steps=1) -> torch.Tensor:
        """Draw the prior variable in one network evaluation with a Meta Flow Map.

            The flow prior step integrates the reverse ODE/SDE from the noise level rho down to
            the data end. An MFM compresses that whole trajectory: `X_{s,u}(.; t, x_t)` maps
            exogenous noise straight to a draw from the conditional posterior `p(x_1 | x_t)`, so
            one evaluation replaces `interpolant_config.num_steps` of them.

            The outer context reproduces what `StochasticInterpolantSampler` would have started
            from: the time `t_rho` at which the interpolant's noise-to-signal ratio equals rho,
            and `x_start` scaled into the interpolant's coordinates at that time. The map itself
            runs the full span, from the noise end `s = 1 - eps` to the data end `u = eps`, and
            is evaluated in residual form, `X_{s,u}(x) = x + (u - s) * v`.

            Parameters:
                x_start (`torch.Tensor`): likelihood variable to condition on, shape (batch, ...).
                rho (float): current annealing coupling.
            Returns:
                `torch.Tensor`: prior sample, same shape as `x_start`.
        """
        eps = self.interpolant.epsilon_t
        t_rho = float(np.clip(self.interpolant.t_from_rho(rho), eps, 1.0 - eps))
        x_cond = x_start * self.interpolant.alpha(t_rho)    # conditioning state at t_rho

        net = model or self.model
        x = torch.randn_like(x_start)                       # exogenous noise, x_0 ~ p_0
        ts = np.linspace(1.0 - eps, eps, num_steps + 1)     # noise end -> data end
        for s_map, u_map in zip(ts[:-1], ts[1:]):
            x = x + (u_map - s_map) * net(x, float(s_map), float(u_map), t_rho, x_cond)
        return x

    def mf_prior_step(self, x_start: torch.Tensor, rho: float, model=None, num_steps=1) -> torch.Tensor:
        """Draw the prior variable in one evaluation with a deterministic Mean Flow map.

            The ablation counterpart to `mfm_prior_step`. A Mean Flow map has no outer context
            to carry the measurement information, so unlike an MFM it does not start from fresh
            noise: it starts *from* the conditioning state at `t_rho` and maps deterministically
            to the data end, `X_{t_rho, eps}(x_cond)`. That makes it the one-step compression of
            the `flow` prior step rather than a fresh posterior draw -- which is exactly the
            property under test, since the resulting prior step is deterministic given `z`.

            Parameters:
                x_start (`torch.Tensor`): likelihood variable to map, shape (batch, ...).
                rho (`float`): current annealing coupling.
            Returns:
                `torch.Tensor`: prior sample, same shape as `x_start`.
        """
        eps = self.interpolant.epsilon_t
        t_rho = float(np.clip(self.interpolant.t_from_rho(rho), eps, 1.0 - eps))
        x_cond = x_start * self.interpolant.alpha(t_rho)    # state in interpolant coordinates
        net = model or self.model
        x = x_cond
        ts = np.linspace(t_rho, eps, num_steps + 1)         # from t_rho down to the data end
        for s_map, u_map in zip(ts[:-1], ts[1:]):
            x = x + (u_map - s_map) * net(x, float(s_map), float(u_map))
        return x

    def __call__(self, measurement, num_samples=1, verbose=True, inspect_trajectory=False, **kwargs) -> Dict[str, torch.Tensor]:

        x = torch.randn(num_samples, *self.img_shape, device=self.device)
        u = torch.zeros_like(x) if self.mode == 'spa' else None
        num_steps = len(self.annealing_rhos)
        pbar = tqdm.trange(num_steps) if verbose else range(num_steps)
        x_list, z_list, u_list = [x.clone()], [], []

        for step in pbar:
            rho = self.annealing_rhos[step]

            # 1. Likelihood step: z ~ p(z|x,u) \propto exp[-f(z) - ||z - (x - u)||^2 / (2 rho^2)].
            anchor = x - u if self.mode == 'spa' else x
            if self.lgvd_config.lgvd:
                z = self.lgvd.sample(anchor, self.forward_operator, measurement, rho, step / num_steps)
            else:
                z = self.forward_operator.proximal_generator(anchor, measurement, self.lgvd_config.tau, rho)

            # 2. Reverse sampling: x ~ p(x|z,u) \propto exp[-g(x) - ||x - (z + u)||^2 / (2 rho^2)].
            with torch.no_grad():
                x_start = z + u if self.mode == 'spa' else z
                if self.accelerate is not None and rho > self.acc_rho_min * (1.0 + 1e-9):
                    # Above the switch point: one map evaluation stands in for the integration.
                    x = (self.mfm_prior_step if self.accelerate == 'mfm' else self.mf_prior_step)(x_start, rho, model=self.acc_model, num_steps=self.acc_steps)
                elif self.prior_step == 'mfm':
                    x = self.mfm_prior_step(x_start, rho)
                elif self.prior_step == 'mf':
                    x = self.mf_prior_step(x_start, rho)
                else:
                    x = self.reverse_sampler.sample(self.model, x_start, SDE=self.sde, rho=rho, correct_timestep=self.correct_timestep, verbose=False)

                # 3. Augmentation step: u ~ N(alpha^2 / (rho^2 + alpha^2) * (x - z), alpha^2 rho^2 / (alpha^2 + rho^2) I).
                if self.mode == 'spa':
                    alpha = self.annealing_alphas[step]
                    scale = alpha ** 2 / (alpha ** 2 + rho ** 2)
                    u = scale * (x - z) + rho * np.sqrt(scale) * torch.randn_like(x)

                if verbose:
                    loss = self.forward_operator.loss(self.forward_operator.unnormalize(x), measurement)
                    loss = (loss / num_samples).sqrt().mean().cpu().item()
                    pbar.set_description(f'[FlowSGS] Avg. Error: {loss:.5e}')

            if inspect_trajectory:
                x_list.append(x.clone())
                z_list.append(z.clone())
                if self.mode == 'spa':
                    u_list.append(u.clone())

        outputs = {'samples': x}
        if inspect_trajectory:
            outputs['x_list'] = torch.stack(x_list, dim=0)
            outputs['z_list'] = torch.stack(z_list, dim=0)
            if self.mode == 'spa':
                outputs['u_list'] = torch.stack(u_list, dim=0)
        return outputs
