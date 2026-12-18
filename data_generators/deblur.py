import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from torchvision import transforms
from tqdm import tqdm

from forward_operators import Deblur
from utils.visualization import visualize_data_deblur

from . import BaseDataGenerator


class DeblurDataGenerator(BaseDataGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.dataset_path = Path(self.data_config.data_path) / 'test' / self.name_data
        
        if self.data_config.name == 'afhq-v2':
            if self.data_config.group == 'all':
                cat_files = list((Path(self.data_config.data_path) / 'test' / 'cat').glob('*.png'))
                dog_files = list((Path(self.data_config.data_path) / 'test' / 'dog').glob('*.png'))
                wild_files = list((Path(self.data_config.data_path) / 'test' / 'wild').glob('*.png'))
                self.files = cat_files + dog_files + wild_files
            else:
                self.files = list((Path(self.data_config.data_path) / 'test' / self.data_config.group).glob('*.png'))
        elif self.data_config.name == 'ffhq':
            # Sort before slicing: `glob` returns filesystem order, so slicing first makes the
            # train/test split depend on the machine the images were downloaded on -- the same
            # seed would then describe a different set of images on a different device.
            self.files = sorted((Path(self.data_config.data_path) / 'images').glob('*.png'))
            self.files = self.files[self.data_config.num_train:]
        else:
            raise NotImplementedError(f'Unsupported dataset: {self.data_config.name}.')
        self.files.sort()
        
        # Create directories.
        (self.dataset_path / 'gt').mkdir(parents=True, exist_ok=True)
        (self.dataset_path / self.operator_config.name / f'psf_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        (self.dataset_path / self.operator_config.name / f'obs_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        (self.dataset_path / self.operator_config.name / f'vis_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=1) if self.data_config.num_channels==1 else transforms.Lambda(lambda x: x),
            transforms.Resize((self.data_config.img_size, self.data_config.img_size)),
        ])
        
        # # # Save dataset information.
        # info_file = os.path.join(self.dataset_path, f'vis_{self.name_operator}', 'info.json')
        # # info = {'config': OmegaConf.to_container(self.inverse_problem_config, resolve=True), }
        # # with open(info_file, 'w') as f:
        # #     json.dump(info, f)
        # self.logger.info('Dataset information saved to %s.', info_file)

    def generate_data(self):
        self.logger.info('Start generating data for %s using %s dataset (seed %s).', self.operator_config.name, self.data_config.name, self.seed)

        for sample_idx, file in tqdm(enumerate(self.files), desc=f'Generating data', total=len(self.files)):
            self.seed_sample(sample_idx)
            gt = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
            gt = self.transforms(gt)
            if self.data_config.normalize:
                gt = (gt - gt.min()) / (gt.max() - gt.min())
            if self.operator_config.name == 'gaussian_deblur':
                psf = Deblur.get_gaussian_kernel(gt.shape[-2:], self.operator_config.sigma_kernel)
            elif self.operator_config.name == 'motion_deblur':
                psf = Deblur.get_motion_kernel(gt.shape[-2:], self.operator_config.intensity)
            else:
                raise NotImplementedError(f'Unsupported deblur type: {self.operator_config.name}.')
                
            obs = Deblur(psf=psf, sigma_noise=self.operator_config.sigma_noise)(gt)
            gt, psf, obs = gt.numpy(), psf.numpy(), obs.numpy()
            np.save(self.dataset_path / 'gt' / f'gt_{sample_idx}.npy', gt)
            np.save(self.dataset_path / self.operator_config.name / f'psf_{self.name_operator}' / f'psf_{sample_idx}.npy', psf)
            np.save(self.dataset_path / self.operator_config.name / f'obs_{self.name_operator}' / f'obs_{sample_idx}.npy', obs)
            
            if sample_idx < self.n_vis:
                visualize_data_deblur(gt, psf[0], obs, sample_idx, self.dataset_path, self.operator_config.name, self.name_operator, self.data_config.cmap)

