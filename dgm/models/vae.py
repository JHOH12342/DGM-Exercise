from __future__ import annotations

from .base import GenerativeModel
from .registry import register_model
import torch
from ..nets.mlp import MLP
from ..nets.conv import ConvEncoder, ConvDecoder

@register_model("vae")
class VAE(GenerativeModel):
    def __init__(self, data_shape, cfg=None):
        super().__init__(data_shape, cfg)
        latent_dim = self.cfg.get("latent_dim")
        self.encoder = MLP(
            in_shape=data_shape,
            out_shape=2*latent_dim,
            act="tanh",
        )
        self.decoder=MLP(
            in_shape=latent_dim,
            out_shape=data_shape,
            act="tanh",
        )

    def loss(self, x):
        raise NotImplementedError
    @torch.no_grad()
    def sample(self, n, return_trajectory=False):
        raise NotImplementedError
