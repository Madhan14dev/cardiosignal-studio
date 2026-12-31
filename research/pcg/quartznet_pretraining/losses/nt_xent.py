import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.07, hard_weight=0.5):
        super().__init__()
        self.temperature = temperature
        self.hard_weight = hard_weight

    def forward(self, z_i, z_j):
        B = z_i.size(0)

        # Normalize
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        z = torch.cat([z_i, z_j], dim=0)  # (2B, D)

        sim = torch.matmul(z, z.T) / self.temperature  # (2B, 2B)

        # Mask self-similarity
        mask = torch.eye(2 * B, device=z.device).bool()
        sim = sim.masked_fill(mask, -1e4)

        # Positives
        pos = torch.cat([
            torch.diag(sim, B),
            torch.diag(sim, -B)
        ])

        # Exponentiated similarity
        exp_sim = torch.exp(sim)

        # Remove positive pairs from negatives
        pos_exp = torch.exp(pos)
        neg = exp_sim.sum(dim=1) - pos_exp

        # 🔥 HARD NEGATIVE REWEIGHTING (CORRECT WAY)
        # weight = exp(sim) → higher sim = harder
        weights = exp_sim / (exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # amplify hard negatives
        neg_weighted = (weights * exp_sim).sum(dim=1)

        # combine with base negatives
        neg = (1 - self.hard_weight) * neg + self.hard_weight * neg_weighted

        # final loss
        loss = -torch.log(pos_exp / (pos_exp + neg + 1e-8))

        return loss.mean()