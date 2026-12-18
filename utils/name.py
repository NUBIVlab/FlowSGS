import re
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig


def get_name_data(config_data: DictConfig) -> str:
    name_list = [config_data.name]
    if config_data.name == 'fastmri':
        name_list.append(f'{config_data.coil}coil')
    elif config_data.name in ['afhq-v2', 'ffhq', 'celeba']:
        if config_data.num_channels == 1:
            name_list.append('grayscale')
        elif config_data.num_channels == 3:
            name_list.append('color')
        else:
            raise NotImplementedError(f'Unsupported number of channels: {config_data.num_channels}.')
    else:
        raise NotImplementedError(f'Unsupported dataset: {config_data.name}.')
    name_list.append(config_data.group)
    name_list.append(f'{config_data.img_size}x{config_data.img_size}')
    if config_data.normalize:
        name_list.append('normalized')
    return '_'.join(name_list)


def get_name_kernel(config: DictConfig) -> str:
    kernel = config.kernel
    if kernel.name == 'gaussian':
        return '_'.join(filter(None, [kernel.name, f'sigma={kernel.sigma:.1e}']))
    elif kernel.name == 'motion':
        return '_'.join(filter(None, [kernel.name, f'intensity={float(kernel.intensity)}']))
    else:
        raise NotImplementedError(f'Unknown kernel type: {kernel.name}.')


def get_name_operator(operator_config: DictConfig) -> str:
    name_list = []
    if operator_config.name == 'compressed_sensing':
        name_list.extend([
            f'num_measurements={operator_config.num_measurements}',
            f'sigma={operator_config.sigma_noise:.1e}'
        ])
    elif operator_config.name == 'mri_cartesian':
        name_list.extend([
            f'{operator_config.mask.name}', 
            f'R={operator_config.mask.acceleration:.1f}', 
            operator_config.mask.orientation, 
            operator_config.mask.pattern,
            f'sigma={operator_config.sigma_noise:.1e}'
        ])
    elif operator_config.name == 'mri_radial':
        name_list.extend([
            f'{operator_config.mask.name}', 
            f'R={operator_config.mask.acceleration:.1f}', 
            f'sigma={operator_config.sigma_noise:.1e}'
        ])
    elif operator_config.name == 'motion_deblur':
        name_list.extend([
            f'intensity={float(operator_config.intensity)}',
            f'sigma={operator_config.sigma_noise:.1e}',
        ])
    elif operator_config.name == 'gaussian_deblur':
        name_list.extend([
            f'sigma_kernel={operator_config.sigma_kernel:.1e}',
            f'sigma={operator_config.sigma_noise:.1e}',
        ])
    elif operator_config.name == 'super-resolution':
        name_list.extend([
            f'factor={operator_config.factor:.1f}', 
            f'sigma={operator_config.sigma_noise:.1e}'
        ])
    elif operator_config.name == 'phase_retrieval':
        name_list.extend([
            f'oversample={operator_config.oversample:.1f}', 
            f'sigma={operator_config.sigma_noise:.1e}'
        ])
    else:
        raise NotImplementedError(f'Unknown forward model name: {operator_config.name}.')
    if operator_config.seed is not None:
        name_list.append(f'seed={operator_config.seed}')
    return '_'.join(filter(None, name_list))


def get_name_optim(optim: DictConfig) -> str:
    return '_'.join(filter(None, [
        f'{optim.optimizer}',
        f'bs={optim.batch_size}',
        f'lr={optim.lr:.1e}',
        f'wd={optim.weight_decay:.1e}',
        f'clip={optim.clip:.1e}'
    ]))


def get_name_model(config: DictConfig) -> str:
    """Directory name of a model, including the `init=` tag from `optim_config` -- so one
        architecture warm-started from different checkpoints never shares a path."""
    model_config, loss_config, optim_config = config.model_config, config.loss_config, config.optim_config
    init = get_init(config)
    if model_config.architecture in ['ncsnpp', 'mfm-ncsnpp', 'mf-ncsnpp']:
        ch_mult_str = '-'.join(map(str, model_config.channel_mult))
        attn_res_str = '-'.join(map(str, model_config.attn_resolutions))
        arch = '-'.join(filter(None, [
            loss_config.schedule,
            model_config.architecture,
            f"objective={loss_config.get('objective', 'mf')}" if model_config.architecture in ('mfm-ncsnpp', 'mf-ncsnpp') else None,
            # Self- and teacher-supervised runs of one objective are different models.
            'distill=teacher' if loss_config.get('distillation') else None,
            f'init={init}' if init else None,
            f'ch={model_config.model_channels}-{ch_mult_str}',
            f'res={model_config.num_res_blocks}',
            f'attn={attn_res_str}',
            f'dropout={model_config.dropout:.1f}',
        ]))
    else:
        raise NotImplementedError(f'Unknown model name: {model_config.name}.')


    optim = get_name_optim(optim_config)

    return '_'.join(filter(None, [arch, optim]))


def get_name_sampler(config_sampler: DictConfig) -> str:
    if config_sampler.name == 'diffusion':
        return "_".join(filter(None, [
            f'schedule={config_sampler.diffusion_scheduler_config.schedule}',
            f'timestep={config_sampler.diffusion_scheduler_config.timestep}',
            f'scaling={config_sampler.diffusion_scheduler_config.scaling}',
            f'sigma={config_sampler.diffusion_scheduler_config.sigma_max:.1e}-{config_sampler.diffusion_scheduler_config.sigma_min:.1e}',
            f'steps={config_sampler.diffusion_scheduler_config.num_steps}',
        ]))
    elif config_sampler.name == 'dps':
        return "_".join(filter(None, [
            f'schedule={config_sampler.diffusion_scheduler_config.schedule}',
            f'timestep={config_sampler.diffusion_scheduler_config.timestep}',
            f'scaling={config_sampler.diffusion_scheduler_config.scaling}',
            f'sigma={config_sampler.diffusion_scheduler_config.sigma_max:.1e}-{config_sampler.diffusion_scheduler_config.sigma_min:.1e}',
            f'steps={config_sampler.diffusion_scheduler_config.num_steps}',
            f'zeta={config_sampler.zeta:.1e}',
        ]))
    elif config_sampler.name == 'pnp-dm':
        annealing, diffusion, lgvd = config_sampler.annealing_scheduler_config, config_sampler.diffusion_scheduler_config, config_sampler.lgvd_config
        name_annealing = '_'.join(filter(None, [
            'annealing',
            f'rho={annealing.rho.max:.1e}-{annealing.rho.min:.1e}-{annealing.rho.decay:.1e}',
            f'steps={annealing.num_steps}',
        ]))
        name_diffusion = '_'.join(filter(None, [
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.sigma_final:.1e}',
            f'steps={diffusion.num_steps}',
        ]))
        name_lgvd = '_'.join(filter(None, [
            'lgvd',
            f'lr={lgvd.lr:.1e}',
            f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
            f'tau={lgvd.tau:.1e}',
            f'steps={lgvd.num_steps}',
        ]))
        if lgvd.lgvd:
            name_llh = name_lgvd
        else:
            name_llh = f'proximal_tau={lgvd.tau:.1e}'
        return '_'.join(filter(None, [
            name_annealing, name_diffusion, name_llh,
            # Absent when false, so existing PnP-DM result paths are untouched.
            'correct-timestep' if config_sampler.get('correct_timestep', False) else None,
        ]))
    elif config_sampler.name == 'daps':
        annealing, diffusion, lgvd = config_sampler.annealing_scheduler_config, config_sampler.diffusion_scheduler_config, config_sampler.lgvd_config
        return '_'.join(filter(None, [
            'annealing',
            f'schedule={annealing.schedule}',
            f'timestep={annealing.timestep}',
            f'sigma={annealing.sigma_max:.1e}-{annealing.sigma_min:.1e}-{annealing.sigma_final:.1e}',
            f'steps={annealing.num_steps}',
            'diffusion',
            f'schedule={diffusion.schedule}',
            f'timestep={diffusion.timestep}',
            f'sigma={diffusion.sigma_min:.1e}-{diffusion.sigma_final:.1e}',
            f'steps={diffusion.num_steps}',
            'lgvd',
            f'lr={lgvd.lr:.1e}',
            f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
            f'tau={lgvd.tau:.1e}',
            f'steps={lgvd.num_steps}',
        ]))
    elif config_sampler.name == 'flow':
        return '_'.join(filter(None, [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'coeff={config_sampler.interpolant_config.diffusion_coeff}',
            (f'eta={config_sampler.interpolant_config.eta:.1e}'
             if config_sampler.interpolant_config.get('eta', 0) else None),
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'sde={config_sampler.sde}',
        ]))
    elif 'pnp-flow' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'alpha={config_sampler.alpha:.1e}',
        ]
        return '_'.join(filter(None, name_list))
    elif 'flowchef' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'step_size={config_sampler.step_size:.1e}',
        ]
        return '_'.join(filter(None, name_list))
    elif config_sampler.name == 'mpc-flow':
        # The default variant (rhc, K = 1, flux2 energy) carries no tags, so its paths are unchanged.
        variant = config_sampler.get('variant', 'rhc')
        horizon_steps = config_sampler.get('horizon_steps', 1)
        energy = config_sampler.get('energy', 'flux2')
        return '_'.join(filter(None, [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'inner_its={config_sampler.inner_its}',
            f'lr={config_sampler.lr:.1e}',
            f'rho={config_sampler.rho:.1e}',
            'variant=dt' if variant == 'dt' else None,
            f'K={horizon_steps}' if variant == 'rhc' and horizon_steps != 1 else None,
            f'energy={energy}' if energy != 'flux2' else None,
        ]))
    elif 'flowdps' in config_sampler.name:
        name_list = [
            f'schedule={config_sampler.interpolant_config.schedule}',
            f'steps={config_sampler.interpolant_config.num_steps}',
            f'step_size={config_sampler.step_size:.1e}',
            f'num_iters={config_sampler.num_iters}',
        ]
        return '_'.join(filter(None, name_list))
    elif 'flowsgs' in config_sampler.name:
        annealing, interpolant, lgvd = config_sampler.annealing_scheduler_config, config_sampler.interpolant_config, config_sampler.lgvd_config
        name_annealing = '_'.join(filter(None, [
            'annealing',
            f'rho={annealing.rho.max:.1e}-{annealing.rho.min:.1e}-{annealing.rho.decay:.1e}',
            f'alpha={annealing.alpha.max:.1e}-{annealing.alpha.min:.1e}-{annealing.alpha.decay:.1e}' if config_sampler.get('mode', 'sp') == 'spa' else None,
            f'steps={annealing.num_steps}',
        ]))
        # A one-step MFM/MF prior integrates nothing, so the diffusion coefficient and the
        # step count no longer describe the run; tag it 'mfm'/'mf' in their place. With
        # `accelerate` the prior is a flow prior that a map only accelerates while rho anneals,
        # so every interpolant parameter still applies and the map is tagged alongside.
        mfm_prior = config_sampler.prior_step in ('mfm', 'mf')
        accelerate = config_sampler.get('accelerate')
        # Tagged only when it moves the switch off rho_min; unset (or equal to rho_min) is the
        # original behaviour and keeps the original path.
        acc_rho_min = config_sampler.get('acc_rho_min')
        if acc_rho_min is False or acc_rho_min is None or float(acc_rho_min) == float(annealing.rho.min):
            acc_rho_min = None
        name_interpolant = '_'.join(filter(None, [
            'interpolant',
            f'schedule={interpolant.schedule}',
            f'coeff={interpolant.diffusion_coeff}' if not mfm_prior else config_sampler.prior_step,
            (f'eta={interpolant.eta:.1e}' if not mfm_prior and interpolant.get('eta', 0) else None),
            None if mfm_prior else f'steps={interpolant.num_steps}',
            f'accelerate={accelerate}' if accelerate else None,
            f"acc-steps={config_sampler.get('acc_steps', 1)}" if accelerate else None,
            f'acc-rho-min={float(acc_rho_min):.1e}' if accelerate and acc_rho_min is not None else None,
        ]))
        name_lgvd = '_'.join(filter(None, [
            'lgvd',
            f'lr={lgvd.lr:.1e}',
            f'lr_min_ratio={lgvd.lr_min_ratio:.1e}',
            f'tau={lgvd.tau:.1e}',
            f'steps={lgvd.num_steps}',
        ]))
        if lgvd.lgvd:
            name_llh = name_lgvd
        else:
            name_llh = f'proximal_tau={lgvd.tau:.1e}'
        name_list = [name_annealing, name_interpolant, name_llh]
        if not mfm_prior:
            name_list.append(f'sde={config_sampler.sde}')
            if config_sampler.correct_timestep:
                name_list.append('correct-timestep')
        return '_'.join(name_list)
    else:
        raise NotImplementedError(f'Unsupported sampler: {config_sampler.name}.')
    
    

def get_init(config_model: DictConfig) -> str:
    """Validated `optim_config.init` -- which pretrained model this flow map warm-starts from.

        `null` trains from scratch, `'flow'` starts from the plain velocity counterpart, and
        `'mf'` starts from the Mean Flow counterpart. Only a Meta Flow Map has the latter: a
        Mean Flow map *is* that counterpart, so `'mf'` is rejected for it rather than silently
        resolving to itself. The value lives with the model rather than with the run because it
        is part of the model's identity -- it appears in the directory name (`init=...`), so one
        architecture warm-started from different checkpoints never shares a save path.
    """
    init = config_model.optim_config.get('init')
    if init is None:
        return None
    architecture = config_model.model_config.architecture
    if architecture not in ('mf-ncsnpp', 'mfm-ncsnpp'):
        raise ValueError(
            f"init={init!r} is only for flow maps; '{architecture}' has no counterpart to start from."
        )
    if init not in ('flow', 'mf'):
        raise ValueError(f"init must be null, 'flow' or 'mf', got {init!r}.")
    if init == 'mf' and architecture != 'mfm-ncsnpp':
        raise ValueError(
            "init='mf' is only for a Meta Flow Map ('mfm-ncsnpp'); a Mean Flow map is itself "
            "that counterpart. Use init='flow'."
        )
    return init


def get_source_model_config(config_model: DictConfig, init: str, config_dir: str='configs/model') -> DictConfig:
    """Model config of the pretrained counterpart a flow map warm-starts from.

        A flow map shares its schedule and base architecture with its source and only adds
        modules on top, so the counterpart is the same config with one tag rewritten:

        - `init='flow'`: drop the `-mfm` (Meta Flow Map) or `-mf` (Mean Flow) tag, so both
          `linear-mfm_ncsnpp_256` and `linear-mf_ncsnpp_256` map to `linear_ncsnpp_256`.
        - `init='mf'`: rewrite `-mfm` to `-mf`, so `linear-mfm_ncsnpp_256` maps to
          `linear-mf_ncsnpp_256`. Only an MFM has a Mean Flow counterpart; this is the
          stronger start, matching the reference implementation's `init_from_dmf`, since the
          source already carries the whole `X_{s,u}` family and only `(t, x_t)` is new.

        Every parameter -- channels, resolution, optimizer -- is taken from that file, so the
        derived checkpoint path matches however the source was actually trained.
    """
    name = config_model.name
    if init == 'flow':
        # Longest tag first: '-mfm' must not be matched as '-mf' plus a stray 'm'.
        for tag in ('-mfm', '-mf'):
            if tag in name:
                source_name = name.replace(tag, '')
                break
        else:
            raise ValueError(
                f"Model '{name}' is not a flow-map config (expected a '-mfm' or '-mf' tag), "
                'so it has no velocity counterpart.'
            )
    elif init == 'mf':
        if '-mfm' not in name:
            raise ValueError(
                f"init='mf' expects a Meta Flow Map ('-mfm') config, got '{name}'. A Mean Flow "
                "map is its own counterpart -- use init='flow' to start it from a velocity model."
            )
        source_name = name.replace('-mfm', '-mf')
    else:
        raise ValueError(f"No warm-start source for init={init!r}.")
    path = Path(config_dir) / f'{source_name}.yaml'
    if not path.is_file():
        raise FileNotFoundError(f"Counterpart config '{path}' not found (derived from '{name}').")
    return OmegaConf.load(path)


def get_init_checkpoint(config: DictConfig, name_data: str, init: str, config_dir: str='configs/model') -> Path:
    """Path of the newest checkpoint of the model a flow map warm-starts from.

        The path is derived, not searched: the source's own `init` comes from its config file,
        so a Mean Flow source that is itself warm-started is found at its `init=flow` path
        while a velocity model, which has no `init` key, is found untagged.
    """
    source_config = get_source_model_config(config.model, init, config_dir)
    model_path = Path(config.model_save_path) / source_config.type / name_data / get_name_model(source_config)
    checkpoints = list(model_path.glob('checkpoint_*epochs.pth'))
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint in '{model_path}'. Train '{source_config.name}' first, "
            'or set model.optim_config.init=null.'
        )
    return max(checkpoints, key=lambda f: int(re.search(r'checkpoint_(\d+)epochs', f.name).group(1)))
