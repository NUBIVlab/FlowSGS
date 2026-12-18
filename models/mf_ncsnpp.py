"""
    NCSNpp adapted into a Mean Flow network, i.e. a deterministic flow map from the paper "Mean flows for one-step generative modeling".
    Adapted from https://github.com/devzhk/InverseBench/blob/main/models/ncsnpp_new.py.
    Official implementation: https://github.com/Lyy-iiis/imeanflow.
"""

import numpy as np
import torch
from torch.nn.functional import silu

from interpolants import get_interpolant
from models.modules import *
from models.ncsnpp import NCSNpp


class MFNCSNpp(NCSNpp):
    """NCSNpp conditioned on both flow-map endpoints (s, u), predicting v_{s,u}(x_s).

        The single addition over the base velocity network is the endpoint embedding `map_u`;
        `s` reuses the pretrained `map_noise` path. It is zero-initialized, so at init the
        network reproduces the underlying flow model exactly for every `u`, which is what lets
        a Mean Flow model be warm-started from a pretrained velocity checkpoint -- the same
        starting point `MFMNCSNpp` uses, so the two arms of the ablation are comparable.

        Times enter through `sigma(.)` rather than raw, so the pretrained `map_noise` weights
        keep the meaning they were trained with.

        Parameters:
            schedule (str): interpolant schedule, used to turn times into the network's
                `sigma` conditioning.
            zero_init (bool): zero-initialize the endpoint conditioner so the network is
                identical to the base flow model at init. Keep True to warm-start from a flow
                checkpoint; set False when training from scratch.
            Remaining parameters are those of `NCSNpp`.
    """

    # Modules a Mean Flow network adds on top of a plain velocity network.
    FLOW_INIT_MODULES = ('map_u',)

    def __init__(self, img_resolution, in_channels, out_channels, model_channels=128,
                 channel_mult_noise=1, schedule='linear', zero_init=True, **kwargs):
        super().__init__(img_resolution=img_resolution, in_channels=in_channels,
                         out_channels=out_channels, model_channels=model_channels,
                         channel_mult_noise=channel_mult_noise, **kwargs)
        self.interpolant = get_interpolant(schedule)
        noise_channels = model_channels * channel_mult_noise
        init_zero = dict(init_mode='xavier_uniform', init_weight=0, init_bias=0)
        init_time = init_zero if zero_init else dict(init_mode='xavier_uniform')

        # The flow-map endpoint u, summed into the global embedding alongside s.
        self.map_u = Linear(in_features=noise_channels, out_features=noise_channels, **init_time)

    @staticmethod
    def _as_batch(v, x):
        """Broadcast a scalar / 0-D / length-1 time to a batch-length 1-D tensor."""
        v = torch.as_tensor(v, device=x.device, dtype=x.dtype)
        if v.ndim == 0:
            v = v.reshape(1)
        if v.shape[0] == 1 and x.shape[0] > 1:
            v = v.expand(x.shape[0])
        return v

    def _embed_time(self, v):
        """The base model's time embedding, including its sin/cos swap."""
        emb = self.map_noise(v)
        return emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)

    def forward(self, x_s, s, u, class_labels=None, augment_labels=None):
        x = x_s
        s, u = (self._as_batch(v, x) for v in (s, u))

        # Mapping. The s-embedding reuses the pretrained path; u is a zero-init addition.
        emb = self._embed_time(self.interpolant.sigma(s))
        emb = emb + self.map_u(self._embed_time(self.interpolant.sigma(u)))
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (torch.rand([x.shape[0], 1], device=x.device) >= self.label_dropout).to(tmp.dtype)
            emb = emb + self.map_label(tmp * np.sqrt(self.map_label.in_features))
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Encoder.
        skips = []
        aux = x
        for name, block in self.enc.items():
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
            else:
                x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                skips.append(x)

        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    x = torch.cat([x, skips.pop()], dim=1)
                x = block(x, emb)
        return aux
