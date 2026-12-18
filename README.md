## [ICLR 2027] FlowSGS: Improving Flow Priors for Inverse Imaging with Stochastic Interpolants

<b>[Tianao Li](https://lukeli0425.github.io/)</b><sup>1,3</sup>, <b>[Xinhui Qian](https://www.linkedin.com/in/xinhuiqian/)</b><sup>2</sup>, <b>[Emma Alexander](https://www.alexander.vision/)</b><sup>1,3</sup>
<br>
<sup>1</sup>Department of Computer Science, Northwestern University, <sup>2</sup>Department of Statistics and Data Science, Northwestern University, <sup>3</sup>NSF-Simons AI Institute for the Sky (SkAI)

_International Conference on Learning Representations (ICLR), 2027_

[![Project Page](https://img.shields.io/badge/Project-Page-purple)](https://nubivlab.github.io/FlowSGS/)&nbsp;
[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13)](https://openreview.net/pdf?id=vlSKh8xmjM)&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2609.20769-b31b1b.svg)](https://arxiv.org/abs/2609.20769)&nbsp;
[![LICENSE](https://img.shields.io/badge/License-MIT-blue)](./LICENSE)&nbsp;

Official code for [_FlowSGS: Improving Flow Priors for Inverse Imaging with Stochastic Interpolants_](https://nubivlab.github.io/FlowSGS/).
This repository is built upon [ShuffleFlow](https://github.com/NUBIVlab/ShuffleFlow) and [InverseBench](https://github.com/devzhk/InverseBench).

<p align="center">
  <img src="figures/teaser/figure_teaser.png" alt="Overview of FlowSGS" width="68.9%">
  <img src="figures/teaser/figure_tradeoff.png" alt="LPIPS versus run time on motion deblurring" width="29.1%">
</p>

(a) FlowSGS iterates between a likelihood step and a prior step, where the former uses proximal sampling or
Langevin dynamics as appropriate to the problem, and the latter solves a reverse-time SDE with a pretrained flow prior.
(b) FlowSGS achieves high efficiency with flow priors, here averaged across 100 samples of motion deblurring
(error bars show standard deviations of the mean).


### Environment setup

The code requires a CUDA GPU: training and sampling run with `torchrun` on the NCCL backend.
Create a conda environment and install the dependencies with
```bash
conda create -n flowsgs python=3.11 -y
conda activate flowsgs
pip install -r requirements.txt
```
Install a [PyTorch](https://pytorch.org/get-started/locally/) build that matches your CUDA version
first if the default one does not.

### Data generation

| Task | `inverse_problem=` | Dataset |
|------|--------------------|---------|
| Toy compressed sensing (Gaussian posterior) | `compressed_sensing` | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), grayscale 64×64 |
| Motion deblurring | `motion_deblur` | [FFHQ](https://github.com/NVlabs/ffhq-dataset) 256×256 |
| Gaussian deblurring | `gaussian_deblur` | FFHQ 256×256 |
| Super-resolution (4×) | `super-resolution` | FFHQ 256×256 |
| CS-MRI (Cartesian, 8×) | `mri_cartesian` | [fastMRI](https://fastmri.med.nyu.edu/) single-coil knee 256×256 |
| CS-MRI (radial, 8×) | `mri_radial` | fastMRI single-coil knee 256×256 |
| Fourier phase retrieval | `phase_retrieval` | FFHQ 256×256 |

First, set `data_path` in the task's config under [`configs/inverse_problem/`](configs/inverse_problem/)
to the directory where the dataset is stored. Then generate the test measurements with
```bash
python generate_data.py inverse_problem=motion_deblur
```
Each test sample is seeded from `inverse_problem.seed` and its index, so regenerating one index or a
subset reproduces the same problem instance. For the toy compressed sensing problem, the Gaussian prior
fitted to CelebA, the measurement and the analytical posterior are created by
[`notebooks/gaussian_toy_example.ipynb`](notebooks/gaussian_toy_example.ipynb).

### Training

All priors share the NCSN++ architecture and are trained for 500 epochs per dataset. Use the
`*_ncsnpp_256` models for FFHQ, `*_ncsnpp_256-1` for fastMRI and `*_ncsnpp_64-1` for CelebA.

1. Train the flow matching prior used by FlowSGS:
```bash
torchrun --standalone --nproc_per_node=gpu train.py model=linear_ncsnpp_256 \
    inverse_problem=motion_deblur \
    pretrained_epochs=0 n_epochs=500
```
Use `model=gvp_ncsnpp_256` or `model=sbdm-vp_ncsnpp_256` for the GVP and VP-SDE interpolant
schedules, and `model=vp_ncsnpp_256` to train the diffusion prior for the diffusion-based baselines.
To draw unconditional samples from the trained prior, use
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_256 \
    inverse_problem=motion_deblur \
    sampler=flow \
    num_samples=4
```
For the diffusion prior, use `model=vp_ncsnpp_256 sampler=diffusion`.

FlowSGS regularizes the KL-optimal diffusion coefficient (`sampler.interpolant_config.eta > 0`)
with the velocity loss of the trained flow prior. Compute it once per checkpoint with
```bash
python compute_velocity_loss.py model=linear_ncsnpp_256 inverse_problem=motion_deblur
```
`sample.py` picks up the curve written next to the checkpoint automatically.

2. Train the Meta Flow Map (MFM) used by FlowSGS (MFM). It is warm-started from a Mean Flow model,
itself warm-started from the flow prior, and distilled with the flow prior:
```bash
torchrun --standalone --nproc_per_node=gpu train.py model=linear-mf_ncsnpp_256 \
    inverse_problem=motion_deblur \
    pretrained_epochs=0 n_epochs=500
torchrun --standalone --nproc_per_node=gpu train.py model=linear-mfm_ncsnpp_256 \
    inverse_problem=motion_deblur model.loss_config.distillation=true \
    pretrained_epochs=0 n_epochs=500
```

### Inference

1. Posterior sampling with FlowSGS on the linear inverse problems:
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_256 \
    inverse_problem=motion_deblur inverse_problem.dataset.idx_list=0-99 \
    sampler=flowsgs sampler.lgvd_config.tau=0.05 sampler.interpolant_config.eta=1e2 \
    num_samples=8
```
The likelihood step uses proximal sampling. For FlowSGS (MFM), which replaces the prior step with
one MFM evaluation during warm-up ($\rho_k > \rho_{\min}$), add
`model@acc_model=linear-mfm_ncsnpp_256 sampler.accelerate=mfm`. For FlowSGS (GVP) and
FlowSGS (VP), use `model=gvp_ncsnpp_256 sampler.interpolant_config.schedule=gvp` and
`model=sbdm-vp_ncsnpp_256 sampler.interpolant_config.schedule=sbdm-vp`.

2. Fourier phase retrieval, with Langevin dynamics in the likelihood step and 100 SDE steps in the
prior step:
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_256 \
    inverse_problem=phase_retrieval inverse_problem.dataset.idx_list=0-99 \
    sampler=flowsgs sampler.lgvd_config.lgvd=true sampler.lgvd_config.tau=0.01 \
    sampler.annealing_scheduler_config.rho.min=0.01 sampler.interpolant_config.num_steps=100 \
    sampler.interpolant_config.eta=1e-3 \
    num_samples=8
```

3. Baselines. The diffusion-based baselines are `sampler=dps`, `pnp-dm` and `daps` with the diffusion
prior (`model=vp_*`), and the flow-based baselines are `sampler=pnp-flow`, `flowchef`, `flowdps` and
`mpc-flow` with the flow prior (`model=linear_*`), using the model suffix of the dataset as in [Training](#training).

### Citation

```bibtex
@inproceedings{li2027flowsgs,
    author    = {Li, Tianao and Qian, Xinhui and Alexander, Emma},
    title     = {FlowSGS: Improving Flow Priors for Inverse Imaging with Stochastic Interpolants},
    booktitle = {International Conference on Learning Representations (ICLR)},
    year      = {2027}
}
```

### Acknowledgements

We gratefully acknowledge the support of the [NSF-Simons AI Institute for the Sky (SkAI)](https://skai-institute.org) via grants NSF AST-2421845 and [Simons Foundation](https://www.simonsfoundation.org) MPS-AI-00010513. This material is based upon work supported by the U.S. National Science Foundation under Award No. 2542022. This research used the Delta advanced computing and data resource, which is supported by the National Science Foundation (award OAC 2005572) and the State of Illinois. Delta is a joint effort of the University of Illinois Urbana-Champaign and its National Center for Supercomputing Applications. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the U.S. National Science Foundation. The authors would like to thank [Yu Sun](https://sunyumark.github.io/), [Deliang Wei](https://github.com/FizzzFizzz), [Rebecca Willett](https://willett.psd.uchicago.edu/), and [Tjitske Starkenburg](https://tstarkenburg.github.io/) for helpful discussions, and three anonymous reviewers for insightful feedback.
