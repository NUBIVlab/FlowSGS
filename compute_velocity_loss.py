"""
    Measure the time-resolved velocity loss L_t of a trained flow model.

    L_t = E_{x0, eps} || v_theta(x_t, t) - (dalpha_t x0 + dsigma_t eps) ||^2,  x_t = alpha_t x0 + sigma_t eps

    i.e. `models.loss.VelocityLoss` with t held fixed instead of sampled. It is the L_t of the
    regularized KL diffusion coefficient (SiT), used by `BaseInterpolant.w_kl_regularized`.
    Because L_t depends only on t (data and noise are marginalized out) it is measured once per
    checkpoint and read back by interpolation at sampling time, so no model call is needed there.

    Measured on `inverse_problem.train_dataset` with `split='val'`; the .json records which
    loader that was, since not every loader's val split is actually held out (the fastMRI loader's is not).

    The curve is saved next to the checkpoint it describes, as an .npy with columns (t, L_t).

    Usage:
        python compute_velocity_loss.py model=linear_ncsnpp_256 inverse_problem=gaussian_deblur
"""

import json
import logging
import os
from pathlib import Path

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0 8.6 9.0'

import hydra
import numpy as np
import torch
from hydra.utils import instantiate

from interpolants import get_interpolant
from utils.logger import setup_logger
from utils.name import *


def velocity_loss_grid(net, images, interpolant, ts, n_noise=4, batch_size=32):
    """L_t on the grid `ts`, using one fixed set of (x0, eps) pairs for every t.

        Common random numbers across t keep the curve smooth, which matters more here than the
        absolute error of any single point: the curve is consumed by interpolation.
    """
    x0 = images.repeat(n_noise, 1, 1, 1)
    eps = torch.randn_like(x0)
    losses = []
    for t_val in ts:
        total, count = 0.0, 0
        for s in range(0, x0.shape[0], batch_size):
            xb, eb = x0[s:s + batch_size], eps[s:s + batch_size]
            t = torch.full([xb.shape[0], 1, 1, 1], float(t_val), device=xb.device)
            alpha, sigma, dalpha, dsigma = interpolant.coeffs(t)
            with torch.no_grad():
                v = net(alpha * xb + sigma * eb, sigma.flatten())
            total += ((v - (dalpha * xb + dsigma * eb)) ** 2).mean(dim=[1, 2, 3]).sum().item()
            count += xb.shape[0]
        losses.append(total / count)
    return np.asarray(losses)


@hydra.main(version_base='1.3', config_path='configs', config_name='velocity_loss')
def compute_velocity_loss(config):
    logger = setup_logger('VelocityLoss', level=logging.INFO)
    logging.basicConfig(level=logging.INFO)

    # Only a velocity model has an L_t: a flow map is called as X_{s,u}, not v(x_t, t), and a
    # diffusion model is preconditioned on sigma with a different target.
    if not config.model.loss_config._target_.endswith('VelocityLoss'):
        raise ValueError(
            f'{config.model.name} is trained with {config.model.loss_config._target_}; L_t is '
            'defined for velocity models (models.loss.VelocityLoss) only.'
        )

    name_data, name_model = get_name_data(config.inverse_problem.dataset), get_name_model(config.model)
    model_path = Path(config.model_save_path) / config.model.type / name_data / name_model
    checkpoint = torch.load(model_path / f'checkpoint_{config.pretrained_epochs}epochs.pth', weights_only=True)
    net = instantiate(config.model.model_config)
    net.load_state_dict(checkpoint['ema_state_dict'])           # EMA weights: what sampling uses
    net.cuda().eval()

    torch.manual_seed(config.velocity_loss.seed)                # the val transform flips at random
    val_set = instantiate(config.inverse_problem.train_dataset, name_data=name_data, split='val')
    num_images = min(config.velocity_loss.num_images, len(val_set))
    images = torch.stack([val_set[i] for i in range(num_images)]).cuda()
    logger.info('Loaded %d-epoch EMA checkpoint and %d of %d images from %s(split=val).',
                config.pretrained_epochs, num_images, len(val_set), type(val_set).__name__)

    interpolant = get_interpolant(config.velocity_loss.schedule)
    eps_t = interpolant.epsilon_t
    # Uniform through the bulk, log-spaced in (1 - t) through the tail: w_kl moves over five
    # decades in the last percent of t, which is exactly where the regularization acts.
    n_bulk, n_tail = config.velocity_loss.num_bulk, config.velocity_loss.num_tail
    ts = np.unique(np.concatenate([
        np.linspace(eps_t, 0.9, n_bulk),
        1.0 - np.logspace(np.log10(0.1), np.log10(eps_t), n_tail),
    ]))

    torch.manual_seed(config.velocity_loss.seed)
    losses = velocity_loss_grid(net, images, interpolant, ts,
                                n_noise=config.velocity_loss.n_noise,
                                batch_size=config.velocity_loss.batch_size)

    out_file = model_path / f'velocity_loss_{config.velocity_loss.schedule}_{config.pretrained_epochs}epochs.npy'
    np.save(out_file, np.stack([ts, losses], axis=1))
    meta = {
        'checkpoint': str(model_path / f'checkpoint_{config.pretrained_epochs}epochs.pth'),
        'weights': 'ema_state_dict', 'schedule': config.velocity_loss.schedule,
        'dataset': type(val_set).__name__, 'split': 'val',
        'num_t': len(ts), 'num_images': num_images, 'n_noise': config.velocity_loss.n_noise,
        'num_pairs_per_t': num_images * config.velocity_loss.n_noise,
        'seed': config.velocity_loss.seed, 'reduction': 'mean over pixels (matches VelocityLoss)',
        'L_t_min': float(losses.min()), 'L_t_max': float(losses.max()), 'L_t_at_t1': float(losses[-1]),
    }
    with open(out_file.with_suffix('.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info('L_t on %d points from %d pairs each -> %s', len(ts), meta['num_pairs_per_t'], out_file)
    logger.info('L_t range [%.4f, %.4f], plateau at t->1: %.4f', losses.min(), losses.max(), losses[-1])


if __name__ == '__main__':
    compute_velocity_loss()
