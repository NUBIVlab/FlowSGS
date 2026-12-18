import logging
from typing import Dict

import torch
from piq import LPIPS, psnr, ssim

from utils.metrics import ece, nll, oodr

from . import BaseEvaluator


def get_covariance_matrix(imgs: torch.Tensor) -> torch.Tensor:
    N = imgs.shape[0]
    # Flatten images to shape [N, D]
    flat_imgs = imgs.reshape(N, -1)
    # Subtract mean over batch
    mean = flat_imgs.mean(0, keepdim=True)
    centered = flat_imgs - mean
    # Compute covariance
    cov = centered.T @ centered / N
    return cov


def _stable_cholesky(mat: torch.Tensor, scale: torch.Tensor, ridge: float = 1e-6,
                     max_tries: int = 6) -> torch.Tensor:
    """Cholesky with adaptive Tikhonov jitter.

    Symmetrizes the input first (kills numerical asymmetry), then retries with
    geometrically increasing jitter until the factorization succeeds. Returns
    the lower-triangular factor of ``mat + lam * I`` for the smallest viable lam.
    """
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    d = sym.shape[-1]
    eye = torch.eye(d, device=sym.device, dtype=sym.dtype)
    lam = ridge * scale
    last_err: Exception = None
    for _ in range(max_tries):
        try:
            return torch.linalg.cholesky(sym + lam * eye)
        except torch._C._LinAlgError as err:
            last_err = err
            lam = lam * 10.0
    raise last_err


def kl_divergence(samples, mean_gt, cov_gt, ridge: float = 1e-6):
    """KL( N(mu_hat, Sigma_hat) || N(mu_gt, Sigma_gt) ) via Cholesky decomposition.

    Cholesky is preferable to LU for PSD matrices: positive pivots are guaranteed,
    log-dets are computed directly from the triangular diagonal (always real), and
    triangular solves are faster than general solves. Computation is performed in
    float64 with symmetrization and an adaptive Tikhonov jitter to be robust to
    numerical asymmetry and rank-deficiency when N << D.
    """
    mean_gt = mean_gt.flatten()
    mean = samples.mean(0).flatten()
    cov = get_covariance_matrix(samples).squeeze()
    cov_gt = cov_gt.squeeze()

    compute_dtype = torch.float64
    cov = cov.to(compute_dtype)
    cov_gt = cov_gt.to(compute_dtype)
    mean_diff = (mean - mean_gt).to(compute_dtype)
    d = cov.shape[0]

    scale = torch.maximum(
        torch.diagonal(cov_gt).abs().mean(),
        torch.diagonal(cov).abs().mean(),
    ).clamp(min=torch.finfo(compute_dtype).eps)

    L_gt = _stable_cholesky(cov_gt, scale, ridge=ridge)
    L = _stable_cholesky(cov, scale, ridge=ridge)

    # tr(cov_gt_r^{-1} cov_r) = ||L_gt^{-1} L||_F^2
    X = torch.linalg.solve_triangular(L_gt, L, upper=False)
    tr_term = X.pow(2).sum()

    # log|cov_gt_r| / |cov_r| from Cholesky diagonals (always real and positive)
    log_ratio = 2 * (L_gt.diagonal().log().sum() - L.diagonal().log().sum())

    # mean_diff^T cov_gt_r^{-1} mean_diff = ||L_gt^{-1} mean_diff||^2
    v = torch.linalg.solve_triangular(L_gt, mean_diff.unsqueeze(-1), upper=False).squeeze(-1)
    quad = v.pow(2).sum()

    return 0.5 * (tr_term + quad - d + log_ratio)


def sgs_stationary(A: torch.Tensor, y: torch.Tensor, mean_prior: torch.Tensor, cov_prior: torch.Tensor,
                   sigma_noise: float, rho: float) -> tuple:
    """Stationary distribution of the split-Gibbs `x` iterate at coupling `rho`.

    Split Gibbs alternates
        z ~ exp(-||y - A z||^2 / 2 sigma^2 - ||x - z||^2 / 2 rho^2),
        x ~ p(x) exp(-||x - z||^2 / 2 rho^2),
    and marginalizing z out of the joint stationary density gives
        pi_rho(x) ∝ p(x) N(y; A x, sigma^2 I + rho^2 A A^T),
    the posterior of the same problem with the measurement noise inflated by the coupling. For a
    Gaussian prior it stays Gaussian, and `rho = 0` returns the exact posterior. This is what a
    perfect prior step and a perfect likelihood step converge to, so the KL it attains is the
    floor of the annealing schedule's final `rho`, independent of the discretization.

    Returns:
        tuple: `(mean, cov)` of `pi_rho`, in float64 on the inputs' device.
    """
    A = A.reshape(-1, A.shape[-1]).double()
    y, mu_0 = y.reshape(-1).double(), mean_prior.reshape(-1).double()
    cov_0 = cov_prior.double()
    num_measurements = A.shape[0]
    eye = torch.eye(num_measurements, dtype=A.dtype, device=A.device)

    # cov(y | x) = sigma^2 I + rho^2 A A^T; at rho = 0 this is the usual sigma^2 I.
    whitened = torch.linalg.solve(sigma_noise ** 2 * eye + rho ** 2 * (A @ A.T), A)   # cov(y|x)^-1 A
    cov = torch.linalg.inv(torch.linalg.inv(cov_0) + A.T @ whitened)
    mean = cov @ (torch.linalg.solve(cov_0, mu_0) + whitened.T @ y)
    return mean, cov


def sgs_kl_floor(A: torch.Tensor, y: torch.Tensor, mean_prior: torch.Tensor, cov_prior: torch.Tensor,
                 mean_pos: torch.Tensor, cov_pos: torch.Tensor, sigma_noise: float, rho: float,
                 num_samples: int = 128, repeats: int = 8, seed: int = 0) -> dict:
    """The lowest `kl-divergence` any split-Gibbs sampler run at coupling `rho` can reach.

    Two terms keep the measured KL above zero. The coupling itself biases the target, by
    `KL(pi_rho || pi)`; and the metric estimates a `D`-dimensional mean and covariance from
    `num_samples` draws, which at `num_samples << D` costs far more than the bias does. Only
    their combination is comparable to a measured curve, so it is estimated the way the metric
    sees it: `repeats` independent sets of exact draws from `pi_rho`, each scored by the same
    `kl_divergence` the evaluator uses.

    Returns:
        dict: `floor` (mean over repeats), `floor_std`, and `bias` (`KL(pi_rho || pi)` alone).
    """
    mean_rho, cov_rho = sgs_stationary(A, y, mean_prior, cov_prior, sigma_noise, rho)
    mean_pos, cov_pos = mean_pos.reshape(-1).double(), cov_pos.double()
    dim = cov_rho.shape[0]

    chol = _stable_cholesky(cov_rho, torch.diagonal(cov_rho).abs().mean())
    generator = torch.Generator(device=cov_rho.device).manual_seed(seed)
    sampled = [kl_divergence((mean_rho + torch.randn(num_samples, dim, generator=generator,
                                                     dtype=cov_rho.dtype, device=cov_rho.device) @ chol.T),
                             mean_pos, cov_pos).item()
               for _ in range(repeats)]
    sampled = torch.tensor(sampled)

    # KL(pi_rho || pi) with both Gaussians known: the bias the coupling leaves behind.
    chol_pos = _stable_cholesky(cov_pos, torch.diagonal(cov_pos).abs().mean())
    tri = torch.linalg.solve_triangular(chol_pos, chol, upper=False)
    centered = torch.linalg.solve_triangular(chol_pos, (mean_rho - mean_pos).unsqueeze(-1), upper=False)
    log_ratio = 2 * (chol_pos.diagonal().log().sum() - chol.diagonal().log().sum())
    bias = 0.5 * (tri.pow(2).sum() + centered.pow(2).sum() - dim + log_ratio)
    return {'floor': sampled.mean().item(), 'floor_std': sampled.std().item(), 'bias': bias.item()}


class GaussianPosteriorEvaluator(BaseEvaluator):
    def __init__(self, forward_operator=None):
        self.eval_batch = 32
        self.lpips = LPIPS(replace_pooling=True, reduction='none').eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)
        metric_list = {
            'psnr': lambda pred, std, samples, gt, mean_pos, cov_pos: psnr(pred.clip(0, 1), gt.clip(0, 1), data_range=1.0, reduction='none'),
            'ssim': lambda pred, std, samples, gt, mean_pos, cov_pos: ssim(pred.clip(0, 1), gt.clip(0, 1), data_range=1.0, reduction='none'),
            'nll': lambda pred, std, samples, gt, mean_pos, cov_pos: nll(gt, pred, std),
            'ece': lambda pred, std, samples, gt, mean_pos, cov_pos: ece(samples, gt),
            'oodr': lambda pred, std, samples, gt, mean_pos, cov_pos: oodr(gt, pred, std),
            'kl-divergence': lambda pred, std, samples, gt, mean_pos, cov_pos: kl_divergence(samples, mean_pos, cov_pos),
        }
        super(GaussianPosteriorEvaluator, self).__init__(metric_list, forward_operator=forward_operator)

    def __call__(self, samples: torch.Tensor, data: Dict, time: float=None, max_vram: float=None):
        mean = samples.mean(0, keepdim=True)
        std = samples.std(0, keepdim=True)
        
        metric_dict = {'time': time, 'max_vram': max_vram}
        self.metric_state['time'].append(time)
        self.metric_state['max_vram'].append(max_vram)
        
        # if self.data_fit_loss:
        #     data_fit_loss = self.eval_data_fitting_loss(mean, data['measurement']).item()
        #     metric_dict['data_fit_loss'] = data_fit_loss
        #     self.metric_state['data_fit_loss'].append(data_fit_loss)
            
        for metric_name, metric_func in self.metric_list.items():
            metric_dict[metric_name] = 0.0
            val = metric_func(mean, std, samples, data['gt'], data['mean_pos'], data['cov_pos']).item()
            metric_dict[metric_name] = val
            self.metric_state[metric_name].append(val)
        return metric_dict
    
    @staticmethod
    def print_metrics(metric_dict: Dict, title: str='', logger: logging.Logger=None):
        if logger is not None:
            logger.info(title.center(60, '-'))
            logger.info(f'PSNR: {metric_dict["psnr"]:.2f}\t   SSIM: {metric_dict["ssim"]:.3f}\t   KL-Divergence: {metric_dict["kl-divergence"]:.3e}')
            logger.info(f'NLL: {metric_dict["nll"]:.2f}\t   ECE: {metric_dict["ece"]:.2f}\t   OODR: {100*metric_dict["oodr"]:.2f}%')
            logger.info(f'Time: {metric_dict["time"]:.1f} s\t  Peak GPU memory: {metric_dict["max_vram"]:.2f} GB')
            logger.info(''.center(60, '-'))
        else:
            print(title.center(60, '-'))
            print(f'PSNR: {metric_dict["psnr"]:.2f}\t   SSIM: {metric_dict["ssim"]:.3f}\t   KL-Divergence: {metric_dict["kl-divergence"]:.3e}')
            print(f'NLL: {metric_dict["nll"]:.2f}\t   ECE: {metric_dict["ece"]:.2f}\t   OODR: {100*metric_dict["oodr"]:.2f}%')
            print(f'Time: {metric_dict["time"]:.1f} s\t  Peak GPU memory: {metric_dict["max_vram"]:.2f} GB')
            print(''.center(60, '-'))