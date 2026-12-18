from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import MultivariateNormal
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from utils.name import *
from utils.torch import *


class FFHQDataset(Dataset):
    def __init__(self, data_path: str, img_size: int, num_channels: int, name_data: str, split: str='train', num_train: int=50000, **kwargs):
        super().__init__()
        self.files = list((Path(data_path) / 'images').glob('*.png'))
        self.files.sort()
        
        self.files = self.files[:int(0.9*num_train)] if split == 'train' else self.files[int(0.9*num_train):num_train]
        self.num_samples = len(self.files)
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=1) if num_channels==1 else transforms.Lambda(lambda x: x),
            transforms.Resize((img_size, img_size)),
            transforms.Normalize(mean=(0.5, ), std=(0.5, )),
            transforms.RandomHorizontalFlip(),
        ])
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.transforms(cv2.cvtColor(cv2.imread(str(self.files[idx])), cv2.COLOR_BGR2RGB))


# class FFHQDatasetFull(Dataset):
#     def __init__(self, data_path: str, img_size: int, num_channels: int, name_data: str, split: str='train', num_train: int=50000, **kwargs):
#         super().__init__()
#         folders = os.listdir(os.path.join(data_path, 'images_1024x1024'))
#         self.files = []
#         for folder in folders:
#             self.files += glob.glob(os.path.join(data_path, 'images_1024x1024', folder, '*.png'))
#         self.files.sort()
        
#         self.files = self.files[:int(0.9*num_train)] if split == 'train' else self.files[int(0.9*num_train):num_train]
#         self.num_samples = len(self.files)
#         self.transforms = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Grayscale(num_output_channels=1) if num_channels==1 else transforms.Lambda(lambda x: x),
#             transforms.Resize((img_size, img_size)),
#             transforms.Normalize(mean=(0.5, ), std=(0.5, )),
#             transforms.RandomHorizontalFlip(),
#         ])
        
#     def __len__(self):
#         return self.num_samples
    
#     def __getitem__(self, idx):
#         return self.transforms(cv2.cvtColor(cv2.imread(self.files[idx]), cv2.COLOR_BGR2RGB))


class fastMRIDataset(Dataset):
    def __init__(self, data_path: str, group: str, name_data: str, split: str='train', **kwargs):
        super().__init__()
        self.dataset_path = Path(data_path) / group / name_data
        self.gt_path = self.dataset_path / 'gt_train'
        files = sorted(self.gt_path.iterdir())
        num_train = int(0.9 * len(files))
        files = files[:num_train] if split == 'train' else files[num_train:]
        self.num_samples = len(files)
        
        self.transforms = transforms.Compose([
            transforms.Normalize(mean=(0.5, ), std=(0.5, )),
            transforms.RandomHorizontalFlip()
        ])
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        gt = self.transforms(torch.from_numpy(np.load(self.gt_path / f'gt_{idx}.npy')))
        return gt


class AFHQv2Dataset(Dataset):
    def __init__(self, data_path: str, group: str, img_size: int, num_channels: int, split: str='train', **kwargs):
        super().__init__()
        if group == 'all':
            cat_files = list((Path(data_path) / 'train' / 'cat').glob('*.png'))
            dog_files = list((Path(data_path) / 'train' / 'dog').glob('*.png'))
            wild_files = list((Path(data_path) / 'train' / 'wild').glob('*.png'))
            self.files = cat_files + dog_files + wild_files
        else:
            self.files = list((Path(data_path) / 'train' / group).glob('*.png'))
        
        num_train = int(0.9 * len(self.files))
        self.files = self.files[:num_train] if split == 'train' else self.files[num_train:]
        self.num_samples = len(self.files)
        
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=1) if num_channels==1 else transforms.Lambda(lambda x: x),
            transforms.Resize((img_size, img_size)),
            transforms.Normalize(mean=(0.5, ), std=(0.5, )),
            transforms.RandomHorizontalFlip(),
        ])
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.transforms(cv2.cvtColor(cv2.imread(str(self.files[idx])), cv2.COLOR_BGR2RGB))


class CelebAGaussianDataset(Dataset):
    def __init__(self, data_path: str, name_data: str, p_male: float=0.5, num_train: int=5000, split: str='train', **kwargs):
        super().__init__()
        self.p_male = p_male
        self.data_path = Path(data_path) / name_data / 'train'
        self.mean_male = torch.from_numpy(np.load(self.data_path / 'mean_male.npy'))
        self.cov_male = torch.from_numpy(np.load(self.data_path / 'cov_male.npy'))
        self.mean_female = torch.from_numpy(np.load(self.data_path / 'mean_female.npy'))
        self.cov_female = torch.from_numpy(np.load(self.data_path / 'cov_female.npy'))
        self.num_samples = int(num_train * 0.9) if split == 'train' else int(num_train * 0.1)
        self.mvn_male = MultivariateNormal(loc=self.mean_male.flatten(), covariance_matrix=self.cov_male)
        self.mvn_female = MultivariateNormal(loc=self.mean_female.flatten(), covariance_matrix=self.cov_female)
        self.N = self.mean_male.shape[-1]
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        if np.random.rand() <= self.p_male:
            return self.mvn_male.sample((1,)).view(1, self.N, self.N)
        else:
            return self.mvn_female.sample((1,)).view(1, self.N, self.N)
            
 

