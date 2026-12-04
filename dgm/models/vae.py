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
        self.latent_dim = self.cfg.get("latent_dim")
        self.encoder = MLP(
            in_shape=data_shape,
            out_shape=2*self.latent_dim,
        )
        self.decoder=MLP(
            in_shape=self.latent_dim,
            out_shape=data_shape,
        )

    def loss(self, x):
        encoder=self.encoder
        decoder=self.decoder

        params = encoder(x)
        mu, log_var = torch.chunk(params, chunks=2, dim=1)

        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)

        z = mu + eps*std

        x_recon = decoder(z)

        recon_loss = 0.5 * (
            x - x_recon
        ).pow(2).sum(dim=1).mean()

        kl_loss = -0.5 * (
            1 + log_var - mu.pow(2) - log_var.exp()
        ).sum(dim=1).mean()

        loss = recon_loss+0.01*kl_loss

        logs = {
            "kl_loss": kl_loss.mean().detach(),
            "recon_loss": recon_loss.mean().detach(),
        }

        for j in range(mu.shape[1]):
            logs[f"encoder_mu_mean_{j}"] = mu[:, j].mean().item()
            logs[f"encoder_mu_std_{j}"] = mu[:, j].std().item()
            logs[f"encoder_std_mean_{j}"] = std[:, j].mean().item()

        for j in range(x_recon.shape[1]):
            logs[f"decoder_mu_mean_{j}"] = x_recon[:, j].mean().item()
            logs[f"decoder_mu_std_{j}"] = x_recon[:, j].std().item()

        return loss, logs
    @torch.no_grad()
    def sample(self, n, return_trajectory=False):
        device = next(self.parameters()).device
        decoder=self.decoder
        z = torch.randn(n,self.latent_dim, device=device)
        traj = [z]
        x_recon = decoder(z)
        traj.append(x_recon)
        traj = torch.stack(traj, dim=0)

        if return_trajectory:
            return x_recon, traj
        else:
            return x_recon