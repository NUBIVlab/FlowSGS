import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from torchvision import transforms
from tqdm import tqdm

from forward_operators import PhaseRetrieval
from utils.phase_retrieval import *
from utils.visualization import visualize_data_pr

from . import BaseDataGenerator


class PhaseRetrievalDataGenerator(BaseDataGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.dataset_path = Path(self.data_config.data_path) / 'test' / self.name_data
        self.operator = PhaseRetrieval(
            oversample=self.operator_config.oversample,
            sigma_noise=self.operator_config.sigma_noise,
        )
        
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
        (self.dataset_path / self.operator_config.name / f'amp_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        (self.dataset_path / self.operator_config.name / f'vis_{self.name_operator}').mkdir(parents=True, exist_ok=True)
        
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=1) if self.data_config.num_channels==1 else transforms.Lambda(lambda x: x),
            transforms.Resize((self.data_config.img_size, self.data_config.img_size)),
        ])
        

    def generate_data(self):
        self.logger.info('Start generating data for %s using %s dataset (seed %s).', self.operator_config.name, self.data_config.name, self.seed)

        for sample_idx, file in tqdm(enumerate(self.files), desc=f'Generating data', total=len(self.files)):
            self.seed_sample(sample_idx)
            gt = cv2.imread(str(file))
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
            gt = self.transforms(gt)
            if self.data_config.normalize:
                gt = (gt - gt.min()) / (gt.max() - gt.min())

            # Call the operator rather than `image_to_amplitude`: `BaseOperator.__call__` is what
            # adds the i.i.d. Gaussian measurement noise of std `sigma_noise` to the amplitude.
            amp = self.operator(gt)
            ifft = self.operator.amplitude_to_image(amp, crop=get_pad(self.operator_config.oversample, gt.shape[-1]))
            gt, amp, ifft = gt.numpy(), amp.numpy(), ifft.numpy()
            np.save(self.dataset_path / 'gt' / f'gt_{sample_idx}.npy', gt)
            np.save(self.dataset_path / self.operator_config.name / f'amp_{self.name_operator}' / f'amp_{sample_idx}.npy', amp)

            if sample_idx < self.n_vis:
                visualize_data_pr(gt, amp, ifft, sample_idx, self.dataset_path, self.operator_config.name, self.name_operator, self.data_config.cmap)
