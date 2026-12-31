import torch
import torch.nn as nn
from models.encoder import PCGEncoder


class PCGClassifier(nn.Module):
    """
    PCG Classifier combining a pre-trained encoder with a classification head.
    
    Args:
        encoder_weights (str, optional): Path to pre-trained encoder weights
        num_classes (int): Number of output classes. Default: 2
    """
    
    def __init__(self, encoder_weights=None, num_classes=2):
        super().__init__()
        
        self.encoder = PCGEncoder(out_dim=256)
        
        if encoder_weights is not None:
            self.encoder.load_state_dict(
                torch.load(encoder_weights, map_location="cpu")
            )
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        """Forward pass through encoder and classifier."""
        features = self.encoder(x)
        return self.classifier(features)
    
    def freeze_encoder(self):
        """Freeze encoder parameters to prevent gradients."""
        for p in self.encoder.parameters():
            p.requires_grad = False
    
    def unfreeze_encoder(self):
        """Unfreeze encoder parameters to allow gradients."""
        for p in self.encoder.parameters():
            p.requires_grad = True
