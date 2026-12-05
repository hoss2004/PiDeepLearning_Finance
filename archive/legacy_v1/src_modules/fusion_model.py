"""
Cross-Modal Deep Fusion Network for Multimodal Financial Chart & Volume Analysis:
Fuses 2D Candlestick Chart Imagery (Spatial Vision) with Quantitative Time-Series
Microstructure Features (Tabular Order Flow) via a Gated Multimodal Unit (GMU).

Academic Formulation:
  Branch A (Vision): ResNet-18 -> 128-d latent visual vector v
  Branch B (Tabular): 3-Layer MLP -> 32-d latent quantitative vector q
  Fusion (GMU): Dynamic gate z = sigmoid(W_z [v; q]) balances vision vs volume
  Output Head: P(Successful Breakout >= +2% over 5 days)
"""

import torch
import torch.nn as nn
import torchvision.models as models

class VisionBranch(nn.Module):
    """Extracts spatial pattern features from 128x128 2D candlestick chart images."""
    def __init__(self, embedding_dim=128, pretrained=True, dropout=0.3):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        in_features = resnet.fc.in_features  # 512
        # Remove original classification layer
        resnet.fc = nn.Identity()
        self.backbone = resnet
        
        self.projection = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.projection(features)

class TabularBranch(nn.Module):
    """Processes 8-factor quantitative volume and price microstructure features."""
    def __init__(self, input_dim=8, embedding_dim=32, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.mlp(x)

class GatedMultimodalUnit(nn.Module):
    """
    Gated Multimodal Unit (GMU):
    Dynamically learns how much to trust visual chart wicks vs numerical volume metrics
    conditioned on the current market state.
    """
    def __init__(self, vision_dim=128, tabular_dim=32, fusion_dim=64):
        super().__init__()
        self.h_v = nn.Linear(vision_dim, fusion_dim)
        self.h_t = nn.Linear(tabular_dim, fusion_dim)
        # Gate generator conditioned on concatenation of both modalities
        self.gate = nn.Sequential(
            nn.Linear(vision_dim + tabular_dim, fusion_dim),
            nn.Sigmoid()
        )

    def forward(self, v, t):
        hv = torch.tanh(self.h_v(v))
        ht = torch.tanh(self.h_t(t))
        concat = torch.cat([v, t], dim=1)
        z = self.gate(concat)
        # Convex combination of modality representations
        h_fused = z * hv + (1.0 - z) * ht
        return h_fused, z

class CrossModalFusionNet(nn.Module):
    """
    Complete Multimodal Financial Neural Network:
    Input: (Chart Image Tensor [B, 3, 128, 128], Tabular Metrics Tensor [B, 8])
    Output: Breakout Success Probability in [0, 1] + Learned Modality Gate z
    """
    def __init__(self, tabular_dim=8, fusion_dim=64, pretrained_vision=True, dropout=0.3):
        super().__init__()
        self.vision_branch = VisionBranch(embedding_dim=128, pretrained=pretrained_vision, dropout=dropout)
        self.tabular_branch = TabularBranch(input_dim=tabular_dim, embedding_dim=32, dropout=dropout*0.7)
        self.gmu = GatedMultimodalUnit(vision_dim=128, tabular_dim=32, fusion_dim=fusion_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout*0.5),
            nn.Linear(32, 1)  # Binary Logits
        )

    def forward(self, img, tabular, return_logits=False):
        v = self.vision_branch(img)
        t = self.tabular_branch(tabular)
        fused, z = self.gmu(v, t)
        logits = self.classifier(fused)
        if return_logits:
            return logits, z
        prob = torch.sigmoid(logits)
        return prob, z

if __name__ == '__main__':
    # Smoke test architecture shapes
    model = CrossModalFusionNet(pretrained_vision=False)
    dummy_img = torch.randn(4, 3, 128, 128)
    dummy_tab = torch.randn(4, 8)
    
    out_prob, gate = model(dummy_img, dummy_tab)
    print("CrossModalFusionNet Forward Pass Successful:")
    print(f"  - Output Probability shape: {out_prob.shape} -> Range: [{out_prob.min().item():.3f}, {out_prob.max().item():.3f}]")
    print(f"  - Modality Gate z shape:    {gate.shape} -> Vision Weight: {gate.mean().item():.3f}")
    tot_params = sum(p.numel() for p in model.parameters())
    print(f"  - Total Parameters:         {tot_params:,}")
