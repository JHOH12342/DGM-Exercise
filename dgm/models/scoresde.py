from __future__ import annotations

from .base import GenerativeModel
from .registry import register_model

from ..nets.unet import UNet
from ..nets.mlp import TimeConditionedMLP
import torch
#VE-SDE using NCSN

@register_model("scoresde")
class ScoreSDE(GenerativeModel):
    def __init__(self, data_shape, cfg=None):
        super().__init__(data_shape, cfg)
        self.N = int(self.cfg.get("N", 1000))
        self.M = int(self.cfg.get("n_steps_each", 2))
        self.r = float(self.cfg.get("noise_signal_r", 0.16))
        sig_min = float(self.cfg.get("sig_min", 0.01))
        sig_max = float(self.cfg.get("sig_max", 1))

        self.register_buffer(
            "sigma_seq",
            torch.logspace(
                torch.log10(torch.tensor(sig_min)).item(),
                torch.log10(torch.tensor(sig_max)).item(),
                steps=self.N,
            ),
        )
        if len(data_shape) == 3:
            self.network=UNet(
                out_ch=1,
            )
        else:
            self.network=TimeConditionedMLP(
            in_shape=data_shape,
            out_shape=data_shape
        )
            
    def loss(self, x):
        b = x.shape[0]
        t = torch.randint(low=0, high=self.N, size=(b,), device=x.device)
        sigma = self.sigma_seq[t]
        sigma = sigma.reshape(b, *([1] * (x.ndim - 1)))

        eps = torch.randn_like(x)
        x_t = x + sigma*eps
        score = self.network(x_t, sigma)

        loss = 0.5 * (
            (sigma * score + eps).square().flatten(1).sum(dim=1)
        ).mean()

        return loss, {"loss": loss.detach().item()}

    def sample(self, n, return_trajectory=False):
        traj = []
        sigma_seq = self.sigma_seq
        sigma_N = sigma_seq[-1]
        eps = torch.randn(n, *self.data_shape)
        x_i = sigma_N*eps
        traj.append(x_i)
        for i in range(self.N - 1, 0, -1):
            score = self.network(x_i, sigma_seq[i])
            x_i_ = x_i + (sigma_seq[i].pow(2) - sigma_seq[i-1].pow(2))*score
            z = torch.randn_like(x_i_)
            x_i = x_i_ + torch.sqrt(sigma_seq[i].pow(2) - sigma_seq[i-1].pow(2))*z
            for j in range(self.M):
                score = self.network(x_i, sigma_seq[i-1])
                z = torch.randn_like(x_i)
                eps = 2*(self.r * torch.norm(z) / torch.norm(score)).pow(2)
                x_i = x_i + eps*score + torch.sqrt(2*eps)*z
            traj.append(x_i)
        traj = torch.stack(traj, dim=0)
        if return_trajectory:
            return x_i, traj
        else:
            return x_i