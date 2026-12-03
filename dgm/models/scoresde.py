from __future__ import annotations

from .base import GenerativeModel
from .registry import register_model

import torch
import math

from ..nets.unet import UNet

@register_model("scoresde")
class ScoreSDE(GenerativeModel):
    def __init__(self, data_shape, cfg=None):
        self.N = int(self.cfg.get("N_steps", 1000))
        self.r = int(self.cfg.get("r", 0.17))
        betas = torch.linspace(0.1, 20, 1000)
        sigma_max = float(self.cfg.get("sigma_max", 1.0))
        sigma_min = float(self.cfg.get("sigma_min", 0.01))

        self.register_buffer(
            "sigma_seq",
            torch.logspace(
                math.log10(sigma_max),
                math.log10(sigma_min),
                steps=self.N,
            )
        )

        self.network = UNet()
        super().__init__(data_shape, cfg)
        raise NotImplementedError

    def loss(self, x):
        B = x.shape[0]
        t = torch.randint(
            0, self.L, (B,), device=x.device
        )
        sigma = self.sigma_seq[t]
        sigma_b = sigma.reshape(
            B, *([1] * (x.ndim - 1))
        )
        epsilon = torch.randn_like(x)
        x_bar = x + sigma_b * epsilon
        score_pred = self.network(x_bar, sigma)
        squared_error = (
            sigma_b * score_pred + epsilon
        ).pow(2)
        loss = 0.5 * squared_error.flatten(1).sum(dim=1).mean()

        return loss, {"loss": loss.detach().item()}

    def sample(self, n, return_trajectory=False):
        N = self.N
        sigma_seq = self.sigma_seq
        sigma = sigma_seq[-1]
        x = sigma * torch.randn(n, self.latent_dim)
        traj = [x]
        for i in range(N-1, 0, -1):
            score = self.network(x, sigma_seq[i])
            new_x = x + (sigma_seq[i].pow(2) - sigma_seq[i-1].pow(2))*score
            z = torch.randn(n, self.latent_dim)
            x = new_x + torch.sqrt(sigma_seq[i].pow(2) - sigma_seq[i-1].pow(2)) * z
            r = self.r
            epsilon = 2*(r*torch.linalg.norm(z) / torch.linalg.norm(score)).pow(2)
            traj.append(x)
            for j in range(1000):
                z = torch.randn(n, self.latent_dim)
                x = x + epsilon*score + torch.sqrt(2*epsilon)*z
        if return_trajectory:
            return x, torch.stack(traj, dim=0)
        else:
            return x