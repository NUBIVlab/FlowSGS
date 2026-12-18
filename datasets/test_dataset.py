from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

from forward_operators import SingleCoilMRI, SuperResolution
from utils.name import *
from utils.torch import *

from . import BaseDataset


class CompressedSensingDataset(BaseDataset):
    def __init__(self, data_path: str, group: str, task: str, name_data: str, name_operator: str, idx_list: List[int]=None, **kwargs):
        super().__init__(task, name_data, name_operator, idx_list, **kwargs)
        self.test_data_path = Path(data_path) / name_data / 'test' / self.task / name_operator
        self.train_data_path = Path(data_path) / name_data / 'train'

    def __getitem__(self, idx):
        gt = torch.from_numpy(np.load(self.test_data_path / f'gt.npy'))
        measurement = torch.from_numpy(np.load(self.test_data_path / f'measurement.npy'))
        A = torch.from_numpy(np.load(self.test_data_path / f'A.npy'))
        mean_pos = torch.from_numpy(np.load(self.test_data_path / f'mean_pos_male.npy'))
        cov_pos = torch.from_numpy(np.load(self.test_data_path / f'cov_pos_male.npy'))
        mean_prior = torch.from_numpy(np.load(self.train_data_path / f'mean_male.npy'))
        cov_prior = torch.from_numpy(np.load(self.train_data_path / f'cov_male.npy'))
        return {'gt': gt, 'measurement': measurement, 'matrix': A, 'mean_pos': mean_pos, 'cov_pos': cov_pos, 'mean_prior': mean_prior, 'cov_prior': cov_prior}


class SingleCoilMRIDataset(BaseDataset):
    def __init__(self, data_path: str, group: str, task: str, name_data: str, name_operator: str, idx_list: List[int]=None, **kwargs):
        super().__init__(task, name_data, name_operator, idx_list, **kwargs)
        self._dataset_path = Path(data_path) / group / name_data
        self._gt_path = self._dataset_path / 'gt_val'
        self._mask_path = self._dataset_path / f'mask_{self.name_operator}'
        self._kspace_path = self._dataset_path / f'kspace_{self.name_operator}'
        # print(self._mask_path)

    def __getitem__(self, idx):
        data_idx = self.idx_map(idx)
        gt = torch.from_numpy(np.load(self._gt_path / f'gt_{data_idx}.npy'))
        mask = torch.from_numpy(np.load(self._mask_path / f'mask_{data_idx}.npy'))
        kspace = torch.from_numpy(np.load(self._kspace_path / f'kspace_{data_idx}.npy'))
        zero_filled = SingleCoilMRI(mask).transpose(kspace).real
        return {'gt': gt, 'measurement': kspace, 'mask': mask, 'zero_filled': zero_filled}


class DeblurDataset(BaseDataset):
    def __init__(self, data_path: str, group: str, task: str, name_data: str, name_operator: str, idx_list: List[int]=None, **kwargs):
        super().__init__(task, name_data, name_operator, idx_list, **kwargs)
        self._dataset_path = Path(data_path) / 'test' / name_data
        self._gt_path = self._dataset_path / 'gt'
        self._psf_path = self._dataset_path / self.task / f'psf_{self.name_operator}'
        self._obs_path = self._dataset_path / self.task / f'obs_{self.name_operator}'

    def __getitem__(self, idx):
        data_idx = self.idx_map(idx)
        gt = torch.from_numpy(np.load(self._gt_path / f'gt_{data_idx}.npy'))
        psf = torch.from_numpy(np.load(self._psf_path / f'psf_{data_idx}.npy'))
        obs = torch.from_numpy(np.load(self._obs_path / f'obs_{data_idx}.npy'))
        return {'gt': gt, 'measurement': obs, 'psf': psf}


class SuperResolutionDataset(BaseDataset):
    def __init__(self, data_path: str, group: str, task: str, name_data: str, name_operator: str, factor: float=4.0, idx_list: List[int]=None, **kwargs):
        super().__init__(task, name_data, name_operator, idx_list, **kwargs)
        self._dataset_path = Path(data_path) / 'test' / name_data
        self._gt_path = self._dataset_path / 'gt'
        self._obs_path = self._dataset_path / self.task / f'obs_{self.name_operator}'
        self.factor = factor
        
    def __getitem__(self, idx):
        data_idx = self.idx_map(idx)
        gt = torch.from_numpy(np.load(self._gt_path / f'gt_{data_idx}.npy'))
        obs = torch.from_numpy(np.load(self._obs_path / f'obs_{data_idx}.npy'))
        bilinear = SuperResolution(factor=self.factor).transpose(obs)
        return {'gt': gt, 'measurement': obs, 'bilinear': bilinear}


class PhaseRetrievalDataset(BaseDataset):
    def __init__(self, data_path: str, group: str, task: str, name_data: str, name_operator: str, idx_list: List[int]=None, **kwargs):
        super().__init__(task, name_data, name_operator, idx_list, **kwargs)
        self._dataset_path = Path(data_path) / 'test' / name_data
        self._gt_path = self._dataset_path / 'gt'
        self._amp_path = self._dataset_path / self.task / f'amp_{self.name_operator}'

    def __getitem__(self, idx):
        data_idx = self.idx_map(idx)
        gt = torch.from_numpy(np.load(self._gt_path / f'gt_{data_idx}.npy')).float()
        amp = torch.from_numpy(np.load(self._amp_path / f'amp_{data_idx}.npy'))
        return {'gt': gt, 'measurement': amp}


