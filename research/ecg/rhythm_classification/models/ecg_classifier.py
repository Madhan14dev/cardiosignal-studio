import torch
import torch.nn as nn
import torch.nn.functional as F


class ECGClassifier(nn.Module):

    def __init__(self, encoder, num_classes=3, max_rr_length=250):
        super().__init__()

        self.encoder = encoder
        self.max_rr_length = max_rr_length

        # ---------------------------
        # ECG Feature Normalization
        # ---------------------------
        self.ecg_norm = nn.LayerNorm(128)

        # ---------------------------
        # RR Processing
        # ---------------------------
        self.rr_proj = nn.Linear(1, 32)

        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_rr_length, 32)
        )

        self.rr_attn = nn.MultiheadAttention(
            embed_dim=32,
            num_heads=4,
            batch_first=True
        )

        # Attention Pooling
        self.rr_pool = nn.Linear(32, 1)

        # ---------------------------
        # Fusion (Gated)
        # ---------------------------
        self.fusion_gate = nn.Sequential(
            nn.Linear(160, 160),
            nn.Sigmoid()
        )

        # ---------------------------
        # Improved Classifier Head
        # ---------------------------
        self.classifier = nn.Sequential(
            nn.Linear(160, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, ecg_signal, rr_intervals, rr_lengths=None):

        B = ecg_signal.size(0)

        # ---------------------------
        # ECG Features
        # ---------------------------
        ecg_features = self.encoder(ecg_signal)  # (B, 128)
        ecg_features = self.ecg_norm(ecg_features)

        # ---------------------------
        # RR Processing
        # ---------------------------
        rr_intervals = rr_intervals.unsqueeze(-1).float()  # (B, L, 1)

        rr_embed = self.rr_proj(rr_intervals)  # (B, L, 32)

        # Add positional encoding
        rr_embed = rr_embed + self.pos_embedding[:, :rr_embed.size(1), :]

        # Mask (for variable length)
        if rr_lengths is not None:
            max_len = rr_embed.size(1)
            rr_mask = (
                torch.arange(max_len, device=rr_embed.device)
                .unsqueeze(0) >= rr_lengths.unsqueeze(1)
            )
        else:
            rr_mask = None

        # Self-attention
        attn_out, _ = self.rr_attn(
            rr_embed,
            rr_embed,
            rr_embed,
            key_padding_mask=rr_mask
        )

        # Residual connection
        attn_out = attn_out + rr_embed

        # ---------------------------
        # Attention Pooling (IMPORTANT)
        # ---------------------------
        weights = self.rr_pool(attn_out)  # (B, L, 1)

        if rr_mask is not None:
            weights = weights.masked_fill(
                rr_mask.unsqueeze(-1), float('-inf')
            )

        weights = torch.softmax(weights, dim=1)

        rr_features = (weights * attn_out).sum(dim=1)  # (B, 32)

        # ---------------------------
        # Fusion (Gated)
        # ---------------------------
        combined = torch.cat([ecg_features, rr_features], dim=1)  # (B, 160)

        gate = self.fusion_gate(combined)
        fused = combined * gate

        # ---------------------------
        # Classification
        # ---------------------------
        logits = self.classifier(fused)

        return logits


class ECGClassifierInference(nn.Module):

    def __init__(self, encoder, num_classes=3, max_rr_length=250):
        super().__init__()

        self.encoder = encoder

        self.ecg_norm = nn.LayerNorm(128)

        self.rr_proj = nn.Linear(1, 32)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_rr_length, 32)
        )

        self.rr_attn = nn.MultiheadAttention(
            embed_dim=32,
            num_heads=4,
            batch_first=True
        )

        self.rr_pool = nn.Linear(32, 1)

        self.fusion_gate = nn.Sequential(
            nn.Linear(160, 160),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(160, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, ecg_signal, rr_intervals):

        # ECG
        ecg_features = self.encoder(ecg_signal)
        ecg_features = self.ecg_norm(ecg_features)

        # RR
        rr_intervals = rr_intervals.unsqueeze(-1).float()
        rr_embed = self.rr_proj(rr_intervals)

        rr_embed = rr_embed + self.pos_embedding[:, :rr_embed.size(1), :]

        attn_out, _ = self.rr_attn(rr_embed, rr_embed, rr_embed)

        attn_out = attn_out + rr_embed

        weights = torch.softmax(self.rr_pool(attn_out), dim=1)
        rr_features = (weights * attn_out).sum(dim=1)

        # Fusion
        combined = torch.cat([ecg_features, rr_features], dim=1)
        fused = combined * self.fusion_gate(combined)

        logits = self.classifier(fused)

        return logits