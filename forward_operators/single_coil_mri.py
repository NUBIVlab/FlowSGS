"""Forward operator for single-coil compressed sensing MRI."""

import numpy as np
import torch

from . import BaseOperator


class SingleCoilMRI(BaseOperator):
    def __init__(self, mask: torch.Tensor=None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mask = mask
    
    @staticmethod
    def ifft(x: torch.Tensor) -> torch.Tensor:
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        x = torch.fft.ifft2(x, dim=(-2, -1), norm='ortho')
        x = torch.fft.fftshift(x, dim=(-2, -1))
        return x

    @staticmethod
    def fft(x: torch.Tensor) -> torch.Tensor:
        x = torch.fft.fftshift(x, dim=(-2, -1))
        x = torch.fft.fft2(x, dim=(-2, -1), norm='ortho')
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        return x
    
    @staticmethod
    def get_cartesian_mask(total_lines: int=320, acceleration: float=4.0, orientation: str='vertical', pattern: str='random') -> np.ndarray:
        """Random Cartesian undersampling mask, drawn from the ambient numpy RNG.

            The RNG is not seeded here: `BaseDataGenerator.seed_sample` seeds it per sample, so
            the mask is a function of `(inverse_problem.seed, sample_idx)` like every other
            per-sample parameter. Seeding inside would both fix one mask for the whole test set
            and silently reset the global RNG for whatever the caller draws next.
        """
        if 1 < acceleration <= 6:
            # Keep 8% of center samples.
            acs_lines = np.floor(0.08 * total_lines).astype(int)
        else:
            # Keep 4% of center samples.
            acs_lines = np.floor(0.04 * total_lines).astype(int)
        
        # Overall sampling budget
        num_sampled_lines = np.floor(total_lines / acceleration)

        # Get locations of ACS lines (!!! Assumes k-space is even sized and centered, true for fastMRI).
        center_line_idx = np.arange((total_lines - acs_lines) // 2, (total_lines + acs_lines) // 2)
        
        # Find remaining candidates
        outer_line_idx = np.setdiff1d(np.arange(total_lines), center_line_idx)
        if pattern == 'random':
            # Sample remaining lines from outside the ACS at random
            random_line_idx = np.random.choice(outer_line_idx, size=int(num_sampled_lines - acs_lines), replace=False)
        elif pattern == 'equispaced':
            # Sample equispaced lines (!!! Only supports integer for now).
            random_line_idx = outer_line_idx[::int(acceleration)]
        else:
            raise NotImplementedError(f'Mask pattern {pattern} not implemented.')

        # Create a mask and place ones at the right locations.
        mask = np.zeros((total_lines))
        mask[center_line_idx] = 1.
        mask[random_line_idx] = 1.

        mask = torch.from_numpy(mask)
        
        if orientation == 'vertical':
            mask = mask[None, None, :].bool().repeat(1, total_lines, 1)
        elif orientation == 'horizontal':
            mask = mask[None, :, None].bool().repeat(1, 1, total_lines)
        else:
            raise NotImplementedError

        return mask
    
    @staticmethod
    def get_radial_mask(img_size: int=320, acceleration: float=4.0) -> torch.Tensor:
        """Radial undersampling mask at a random offset, drawn from the ambient numpy RNG.

            Seeded per sample by `BaseDataGenerator.seed_sample`; see `get_cartesian_mask`. A
            private `default_rng()` must not be used unseeded -- it would draw from OS entropy
            and ignore that seeding entirely.
        """
        num_lines = max(1, int(np.round(img_size / acceleration)))
        angles = np.linspace(0, np.pi, num_lines, endpoint=False) + np.random.uniform(0, np.pi / num_lines)

        yy, xx = np.meshgrid(np.arange(img_size) - img_size//2, np.arange(img_size) - img_size//2, indexing="ij")
        mask = np.zeros((img_size, img_size), dtype=bool)
        for theta in angles:
            d = np.abs(xx * np.sin(theta) - yy * np.cos(theta))
            mask |= d < 0.5

        return torch.from_numpy(mask[None, :, :])
        
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return torch.view_as_real(self.mask * self.fft(img))

    def transpose(self, kspace: torch.Tensor) -> torch.Tensor:
        return self.ifft(torch.view_as_complex(kspace))
    
    @staticmethod
    def _negate_freq(t: torch.Tensor) -> torch.Tensor:
        """Map a spectrum onto its negated frequencies, `t[k] -> t[(-k) mod N]`.

            `fft` returns standard FFT ordering (it ends in `ifftshift`), so index 0 is DC and
            negation is a flip followed by a unit roll on both spatial axes.
        """
        return torch.roll(torch.flip(t, dims=(-2, -1)), shifts=(1, 1), dims=(-2, -1))

    def proximal_generator(self, x, y, sigma, rho):
        """Exact sample from the likelihood step, the closed-form alternative to Langevin.

            Draws `z ~ p(z | x, y) \propto exp[-||A(unnormalize(z)) - y||^2 / (2 sigma^2)
            - ||z - x||^2 / (2 rho^2)]`, the same density `LangevinDynamics.sample` targets
            through `gradient` -- so `unnorm_scale` must appear here too (see `gradient`);
            omitting it would rescale data fidelity relative to the Langevin arm and make the
            two incomparable.

            With `A = M . F` for a unitary `F` and a 0/1 mask `M`, the precision is diagonal in
            the Fourier domain, so the draw is exact and costs two transforms. For real `z` the
            relevant operator is `Re(F^H M F)`, which is diagonal with the *symmetrized* mask
            `(M(w) + M(-w)) / 2` -- the Cartesian masks here are not symmetric under `w -> -w`,
            so the symmetrization is load bearing.

            Sampling uses perturbation-optimization (Matheron's rule): perturb the measurement
            and the anchor, then solve, which yields an exact draw without forming a square root.

            Parameters:
                x (torch.Tensor): anchor, model space, shape (batch_size, ...).
                y (torch.Tensor): observation, shape (1, ...), real view of masked k-space.
                sigma (float): likelihood noise scale (`tau` in `lgvd_config`).
                rho (float): current annealing coupling.
            Returns:
                torch.Tensor: exact posterior draw, same shape as `x`.
        """
        s, shift = self.unnorm_scale, self.unnorm_shift
        mask = self.mask.to(device=x.device, dtype=x.dtype)

        y_c = torch.view_as_complex(y.contiguous().to(x.device))
        # A(unnormalize(z)) = s * M F z + c, so shift the observation into the model-space problem.
        c = s * shift * mask * self.fft(torch.ones_like(x[:1]))
        y_t = (y_c - c) / s

        # Perturbation-optimization. `loss` sums over the real view, so each real component of
        # y_t has variance (sigma/s)^2 -- real and imaginary parts are perturbed independently
        # at that scale, with no 1/sqrt(2).
        # The perturbation must be independent per sample: `y` carries a batch dim of 1, so
        # drawing at its shape would share one realization across the whole batch and bias the
        # draw toward that single perturbation.
        noise_k = torch.view_as_complex(
            torch.randn(x.shape[0], *y_t.shape[1:], 2, device=x.device, dtype=x.dtype)
        )
        y_p = y_t + (sigma / s) * noise_k
        x_p = x + rho * torch.randn_like(x)

        rhs = (s ** 2 / sigma ** 2) * self.ifft(mask * y_p).real + x_p / rho ** 2

        mask_sym = 0.5 * (mask + self._negate_freq(mask))
        d = (s ** 2 / sigma ** 2) * mask_sym + 1.0 / rho ** 2
        return self.ifft(self.fft(rhs) / d).real

    def load_parameters(self, data: dict):
        self.mask = data['mask'].to(self.device)
    