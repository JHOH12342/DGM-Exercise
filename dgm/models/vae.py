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
        self.obs_std = float(self.cfg.get("obs_std", 0.1))
        self.batch_data = 100
        self.latent_dim = 2

        self.encoder = MLP(
            in_shape=data_shape,
            out_shape=2 * self.latent_dim,
            hidden=256,
            n_layers=3,
            act="tanh"
        )

        self.decoder = MLP(
            in_shape=self.latent_dim,
            out_shape=2 * data_shape[0],
            hidden=256,
            n_layers=3,
            act="tanh"
        )

    def loss(self, x):
        encoder = self.encoder
        decoder = self.decoder
        params = encoder(x)
        mu, logvar = params.chunk(2, dim=1)
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        z = mu + std * epsilon

        kl_loss = -0.5* (
            1 + logvar - mu.pow(2) - logvar.exp()
        ).sum(dim=1).mean()

        recon_params = decoder(z)
        recon_mu, recon_logvar = recon_params.chunk(2, dim=1)

        recon_loss = 0.5 * (
            recon_logvar + (x - recon_mu).square() * torch.exp(-recon_logvar)
        ).flatten(1).sum(dim=1).mean()

        loss = kl_loss+recon_loss

        return loss, {
            "kl_loss": float(kl_loss.detach()),
            "recon_loss": float(recon_loss.detach()),
        }
    @torch.no_grad()
    def sample(self, n, return_trajectory=False):
        device = next(self.parameters()).device

        z = torch.randn(n, self.latent_dim, device=device)

        recon_params = self.decoder(z)
        recon_mu, recon_logvar = recon_params.chunk(2, dim=1)
        recon_std = torch.exp(0.5 * recon_logvar)

        epsilon = torch.randn_like(recon_std)
        x = recon_mu + recon_std * epsilon

        return x
