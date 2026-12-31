import torch
import torch.nn.functional as F


class NTXentLoss(torch.nn.Module):

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):

        batch_size = z_i.shape[0]

        z = torch.cat([z_i, z_j], dim=0)

        sim = F.cosine_similarity(
            z.unsqueeze(1),
            z.unsqueeze(0),
            dim=2
        )

        sim /= self.temperature

        labels = torch.arange(batch_size).to(z.device)
        labels = torch.cat([labels, labels], dim=0)

        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(z.device)

        sim = sim.masked_fill(mask, -9e15)

        positives = torch.cat([
            torch.diag(sim, batch_size),
            torch.diag(sim, -batch_size)
        ])

        numerator = torch.exp(positives)

        denominator = torch.sum(torch.exp(sim), dim=1)

        loss = -torch.log(numerator / denominator)

        return loss.mean()