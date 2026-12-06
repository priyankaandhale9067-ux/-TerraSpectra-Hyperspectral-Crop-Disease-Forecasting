import torch
import torch.nn as nn

class TerraSpectraHybrid(nn.Module):
    def __init__(self, spectral_bands=30, patch_size=15, num_classes=3, embed_dim=64):
        super().__init__()
        
        # 1. 3D-CNN Backbone (Extracts spatial + spectral signatures)
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )
        
        # Flatten spectral & channel dims into token embeddings per spatial pixel
        flattened_features = 16 * spectral_bands
        self.token_projection = nn.Linear(flattened_features, embed_dim)
        
        # Positional Encoding for spatial patch tokens (patch_size * patch_size)
        num_tokens = patch_size * patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, embed_dim))
        
        # 2. Vision Transformer Encoder (Learns global spectral correlations)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=128, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 3. Classification Head (0: Healthy, 1: Early Fungal Stress, 2: Severe Blight)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        # x shape: (Batch, 1, Spectral, Height, Width)
        x = self.conv3d(x) 
        B, C, D, H, W = x.shape
        
        # Rearrange to (Batch, H*W tokens, C*D features)
        x = x.permute(0, 3, 4, 1, 2).reshape(B, H * W, C * D)
        
        # Project to embedding dimension & add positional embeddings
        tokens = self.token_projection(x) + self.pos_embedding
        
        # Pass through Transformer self-attention
        encoded = self.transformer(tokens)
        
        # Global average pooling across tokens -> classify center pixel
        pooled = encoded.mean(dim=1)
        return self.classifier(pooled)