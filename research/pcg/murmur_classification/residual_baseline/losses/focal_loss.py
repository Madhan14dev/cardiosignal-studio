import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Paper: "Focal Loss for Dense Object Detection"
    https://arxiv.org/abs/1708.02002
    
    Args:
        alpha (float or Tensor): Weighting factor in range (0,1) to balance
            positive vs negative examples or a list of weights for each class.
        gamma (float): Exponent of the modulating factor (1 - p_t) ^ gamma.
            Default: 2.0
    """
    
    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        """
        Args:
            logits (Tensor): Model output, shape (N, C) where C is number of classes
            targets (Tensor): Ground truth labels, shape (N,)
        
        Returns:
            Tensor: Scalar loss value
        """
        ce = nn.functional.cross_entropy(
            logits, targets, reduction="none"
        )
        pt = torch.exp(-ce)
        loss = self.alpha[targets] * (1 - pt) ** self.gamma * ce
        return loss.mean()
