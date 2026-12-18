import gc
import logging
import os
import warnings
from pathlib import Path
from time import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0 8.6 9.0'
    
import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.distributed import (destroy_process_group, init_process_group,
                               is_initialized)

import wandb
from utils.dataio import *
from utils.logger import setup_logger
from utils.metrics import *
from utils.name import *
from utils.torch import *
from utils.visualization import *

warnings.filterwarnings('ignore', category=UserWarning, module='torchvision.models._utils')


@hydra.main(version_base='1.3', config_path='configs', config_name='sample')
def posterior_sampling(config):
    if config.wandb:
        wandb.init(project=config.inverse_problem.operator.name, 
                   group=config.sampler.name, 
                   config=OmegaConf.to_container(config), 
                   reinit="finish_previous")
        config = OmegaConf.create(dict(wandb.config))
    
    # Create result path.
    name_data = get_name_data(config.inverse_problem.dataset)
    name_operator = get_name_operator(config.inverse_problem.operator)
    name_sampler = get_name_sampler(config.sampler)
    result_path = Path(config.result_path) / config.inverse_problem.name / name_data / name_operator / config.sampler.name / name_sampler
    result_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize distributed training.
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"])) # Set the device for this process.
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    device_count, device_name = torch.cuda.device_count(), torch.cuda.get_device_name()
    
    # Set up logger.
    logger = setup_logger(config.sampler.display_name, level=logging.INFO if global_rank == 0 else logging.ERROR)
    logger.info('Start posterior sampling with %s for %s.', config.sampler.display_name, config.inverse_problem.name)
    logger.info('GPU: %s x %s.', device_count, device_name)
    
    testset = instantiate(config.inverse_problem.dataset, task=config.inverse_problem.name, name_data=name_data, name_operator=name_operator, _recursive_=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False)
    
    img_shape = [config.inverse_problem.dataset.num_channels, config.inverse_problem.dataset.img_size, config.inverse_problem.dataset.img_size]
    
    # Load pretrained model.
    name_model = get_name_model(config.model)
    model_save_path = Path(config.model_save_path) / config.model.type / name_data / name_model
    checkpoint = torch.load(model_save_path / f'checkpoint_{config.pretrained_epochs}epochs.pth', weights_only=True)
    model = instantiate(config.model.model_config)
    model.load_state_dict(checkpoint['ema_state_dict'])
    logger.info('Successfully loaded checkpoint from %s epochs.', config.pretrained_epochs)
    model.to(local_rank).eval()

    # Load velocity-loss curve.
    interpolant_config = config.sampler.get('interpolant_config')
    if interpolant_config is not None and interpolant_config.get('eta') and interpolant_config.get('loss_curve') is None:
        curve = model_save_path / f'velocity_loss_{interpolant_config.schedule}_{config.pretrained_epochs}epochs.npy'
        if curve.is_file():
            interpolant_config.loss_curve = str(curve)      # config values stay plain strings (logged as JSON)
            logger.info('Velocity-loss curve for eta=%s: %s', interpolant_config.eta, curve)
        else:
            logger.warning('eta=%s but no curve at %s; falling back to auto-resolution.', interpolant_config.eta, curve)
    
    extra = {}
    if config.sampler.get('accelerate'):
        acc_config = config.get('acc_model')
        if acc_config is None:
            raise ValueError("sampler.accelerate is set but acc_model is null; select the flow-map "
                             'config to use while rho anneals, e.g. acc_model=linear-mf_ncsnpp_256.')
        acc_epochs = config.acc_pretrained_epochs or config.pretrained_epochs
        acc_path = (Path(config.model_save_path) / acc_config.type / name_data / get_name_model(acc_config)
                    / f'checkpoint_{acc_epochs}epochs.pth')
        acc_model = instantiate(acc_config.model_config)
        acc_model.load_state_dict(torch.load(acc_path, weights_only=True)['ema_state_dict'])
        extra['acc_model'] = acc_model.to(local_rank).eval()
        logger.info('accelerate=%s: map from %s', config.sampler.accelerate, acc_path)

    forward_operator = instantiate(config.inverse_problem.operator)
    sampler = instantiate(config.sampler, img_shape=img_shape, model=model, forward_operator=forward_operator, device=torch.device(f'cuda:{local_rank}'), **extra)
    evaluator = instantiate(config.inverse_problem.evaluator, forward_operator=forward_operator)
    
    for idx, data in enumerate(test_loader):
        for key, value in data.items():
            data[key] = value.cuda() if isinstance(value, torch.Tensor) else value
                
        data_idx = testset.idx_map(idx)
        logger.info(f'Running posterior sampling on test sample {data_idx} ...')
        sample_dir = result_path / f'{data_idx}'
        sample_dir.mkdir(parents=True, exist_ok=True)

        torch.cuda.reset_peak_memory_stats()
        
        forward_operator.load_parameters(data)

        t_start = time()
        outputs = sampler(
            measurement=data['measurement'], 
            num_samples=config.num_samples//world_size,
            verbose=config.verbose and global_rank == 0,
            inspect_trajectory=config.inspect_trajectory and global_rank == 0
        )
        samples = gather_tensors(outputs['samples'])
        samples = forward_operator.unnormalize(samples)
        t_end = time()
        
        with torch.no_grad():
            vram = device_count * torch.cuda.max_memory_allocated() / 1024 ** 3
            metrics = evaluator(samples, data, t_end-t_start, vram)
            evaluator.print_metrics(metrics, title=f' Metric results on sample {data_idx}: ', logger=logger)
        
        # Save log.
        log = {
            'config': OmegaConf.to_container(config, resolve=True), 
            'gpu': device_name, 'device_count': device_count,
            **metrics
        }
        save_log(sample_dir, log, num_samples=config.num_samples)
        if config.wandb:
            wandb.log(metrics, step=idx)
        
        # Save results.
        samples = samples.squeeze(1).detach().cpu().numpy()
        mean, std = samples.mean(0), samples.std(0)
        results = {'mean': mean, 'std': std, 'samples': samples[:config.num_samples_save]}
        if config.inspect_trajectory:
            results['x_list'] = forward_operator.unnormalize(gather_tensors(outputs['x_list'], dim=1))
            results['z_list'] = forward_operator.unnormalize(gather_tensors(outputs['z_list'], dim=1))
        torch.save(results, sample_dir / f'results_{config.num_samples}samples.pth')
        
        # Visualization.
        if config.inverse_problem.name == 'compressed_sensing':
            visualize_samples_cs(sample_dir, data.copy(), results, log, config.num_samples, config.inverse_problem.dataset.cmap)
        elif 'mri' in config.inverse_problem.name:
            visualize_samples_mri(sample_dir, data.copy(), results, log, config.num_samples, config.inverse_problem.dataset.cmap)
        elif 'deblur' in config.inverse_problem.name:
            visualize_samples_deblur(sample_dir, data.copy(), results, log, config.num_samples, config.inverse_problem.dataset.cmap)
        elif config.inverse_problem.name == 'super-resolution':
            visualize_samples_sr(sample_dir, data.copy(), results, log, config.num_samples, config.inverse_problem.dataset.cmap)
        elif config.inverse_problem.name == 'phase_retrieval':
            visualize_samples_pr(sample_dir, data.copy(), results, log, config.num_samples, config.inverse_problem.dataset.cmap)
        visualize_calibration(sample_dir, data.copy(), results)
        
        logger.info('Results saved to %s.', sample_dir)

        # Free GPU memory for next iteration: run GC then release cached allocator memory.
        del mean, std, results, metrics, log, data
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate the metrics.
    metric_aggregated = evaluator.aggregate()
    evaluator.print_metrics(metric_aggregated, title=' Aggregated metric results: ', logger=logger)
    if config.wandb:
        wandb.log(metric_aggregated)
        wandb.finish()


if __name__ == '__main__':
    try:
        posterior_sampling()
    finally:
        if is_initialized():
            destroy_process_group()
    