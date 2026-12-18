from abc import ABC, abstractmethod
from typing import Dict

import torch
from torch.autograd import grad


class BaseOperator(ABC):
    def __init__(self, sigma_noise=0.0, unnorm_shift=0.0, unnorm_scale=1.0, device='cuda', **kwargs):
        self.sigma_noise = sigma_noise
        self.unnorm_shift = unnorm_shift
        self.unnorm_scale = unnorm_scale
        self.device = device
        
    @abstractmethod
    def load_parameters(self, data: Dict):
        pass

    @abstractmethod
    def forward(self, inputs, **kwargs):
        '''
        inputs : torch.tensor with shape (batch_size, ...).
                 Note that inputs are in the *physical* range the measurement was generated in
                 (e.g. [0, 1] for images), NOT the [-1, 1] input range of the pre-trained model.
                 A caller holding a model-space tensor must `unnormalize()` it first; see `gradient`.
        '''
        pass

    def __call__(self, x, **kwargs):
        measurement = self.forward(x, **kwargs)
        return measurement + self.sigma_noise * torch.randn_like(measurement)


    def gradient(self, pred, observation, return_loss=False):
        """
            Use torch.autograd to compute gradient w.r.t. predicted parameters,
                i.e., \nabla_{pred} loss(unnormalize(pred), observation).
            `pred` is in model space, so the `unnormalize` has to stay inside the differentiated
                expression: rebinding it to the same name makes autograd differentiate w.r.t. the
                unnormalized tensor instead, dropping the d(unnormalize)/d(pred) = `unnorm_scale`
                factor and silently rescaling the data-fidelity term for every caller.
            Note that some inverse problems may not support torch.autograd.grad or do not allow for gradient access.
        Args:
            - pred (torch.tensor): predicted parameters (not measurement), shape (batch_size, ...)
            - observation (torch.tensor): observed data, shape (1, ...)
            - return_loss (bool): whether to return loss scale
        Returns:
            - pred_grad (torch.tensor): gradient of loss w.r.t. predicted parameters, shape (batch_size, ...)
            - loss (torch.tensor): loss value, shape (batch_size, ) if return_loss is True
        """
        pred_tmp = pred.clone().detach().requires_grad_(True)
        loss = self.loss(self.unnormalize(pred_tmp), observation)
        pred_grad = grad(loss.sum(), pred_tmp)[0]
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

    def loss(self, pred, observation, **kwargs):
        """
            data consistency loss between prediction and given observation
            default as L2 loss (summation over batches)
        Args:
            - pred (torch.tensor): predicted parameters (not measurement), shape (batch_size, ...)
            - observation (torch.tensor): observed data, shape (1, ...)
        Returns:
            - loss (torch.tensor): loss value, shape (batch_size, )
        """
        # print(pred.flatten(start_dim=1).shape, observation.flatten(start_dim=1).shape)
        return (self.forward(pred) - observation).square().flatten(start_dim=1).sum(dim=1)
    
    def loss_m(self, measurements, observation):
        '''
        Calculate the loss function for a batch of measurements
        Args:
            - measurements (torch.tensor): measurements of predicted signal
            - observation (torch.tensor): actual observation
        '''
        return (measurements - observation).square().flatten(start_dim=1).sum(dim=1)
    
    @torch.enable_grad()
    def gradient_m(self, measurements, observation):
        '''
        Gradient of the loss function w.r.t. measurements
        Args:
            - measurements (torch.tensor): measurements of predicted signal, (batch_size, ...)
            - observation (torch.tensor): actual observation, (batch_size, ...)
        '''
        mea_tmp = measurements.clone().detach().requires_grad_(True)
        loss = self.loss_m(mea_tmp, observation).sum()
        grad_m = grad(loss, mea_tmp)[0]
        return grad_m   
        
    def unnormalize(self, inputs):
        return (inputs + self.unnorm_shift) * self.unnorm_scale
    
    def normalize(self, inputs):
        return inputs / self.unnorm_scale - self.unnorm_shift
    
    def close(self):
        # release resources if necessary
        pass