
"""
TerraSpectra - Hybrid 3D-CNN Vision Transformer

Purpose:
    Extract spatial and spectral features from hyperspectral images
    and classify crop health conditions.

Classes:
    TerraSpectraHybrid: Hybrid deep learning architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TerraSpectraHybrid(nn.Module):

    def __init__(
        self,
        spectral_bands=30,
        patch_size=15,
        num_classes=3,
        embed_dim=64,
        dropout=0.2
    ):
        super(TerraSpectraHybrid, self).__init__()

        self.spectral_bands = spectral_bands
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # 1. 3D-CNN Feature Extraction
        self.conv3d = nn.Sequential(
            nn.Conv3d(
                1, 8,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm3d(8),
            nn.GELU(),

            nn.Conv3d(
                8, 16,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm3d(16),
            nn.GELU(),

            nn.MaxPool3d(
                kernel_size=(1, 2, 2)
            ),

            nn.Dropout3d(dropout)
        )

        # 2. Feature Projection
        flattened_features = 16 * spectral_bands

        self.token_projection = nn.Sequential(
            nn.Linear(flattened_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

        # 3. Learnable Spatial Positional Embeddings
        self.pos_embedding = nn.Parameter(
            torch.randn(
                1,
                patch_size * patch_size,
                embed_dim
            ) * 0.02
        )

        self.position_dropout = nn.Dropout(dropout)

        # 4. Vision Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.encoder_norm = nn.LayerNorm(embed_dim)

        # 5. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )

    def _get_positional_embedding(self, height, width):

        original_size = self.patch_size

        if height == original_size and width == original_size:
            return self.pos_embedding

        # Reshape positional embeddings into a 2D spatial grid
        position = self.pos_embedding.reshape(
            1,
            original_size,
            original_size,
            self.embed_dim
        )

        position = position.permute(0, 3, 1, 2)

        # Resize embeddings for different input dimensions
        position = F.interpolate(
            position,
            size=(height, width),
            mode="bilinear",
            align_corners=False
        )

        position = position.permute(0, 2, 3, 1)

        return position.reshape(
            1,
            height * width,
            self.embed_dim
        )

    def forward(self, x):

        # Expected input: (Batch, 1, Spectral, Height, Width)
        if x.ndim != 5:
            raise ValueError(
                "Expected 5D input: "
                "(Batch, 1, Spectral, Height, Width)"
            )

        if x.shape[1] != 1:
            raise ValueError("Input channel dimension must be 1.")

        if x.shape[2] != self.spectral_bands:
            raise ValueError(
                f"Expected {self.spectral_bands} spectral bands, "
                f"but received {x.shape[2]}."
            )

        # Extract spatial and spectral features
        features = self.conv3d(x)

        batch, channels, depth, height, width = features.shape

        # Rearrange features into spatial tokens
        features = features.permute(
            0, 3, 4, 1, 2
        ).reshape(
            batch,
            height * width,
            channels * depth
        )

        # Project features into transformer embeddings
        tokens = self.token_projection(features)

        # Add spatial positional information
        position = self._get_positional_embedding(
            height,
            width
        )

        tokens = tokens + position

        tokens = self.position_dropout(tokens)

        # Transformer feature learning
        encoded = self.transformer(tokens)

        encoded = self.encoder_norm(encoded)

        # Global average pooling
        pooled = encoded.mean(dim=1)

        # Classification logits
        logits = self.classifier(pooled)

        return logits

    def predict_proba(self, x):

        """
        Return class probabilities for each input sample.
        """

        self.eval()

        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.softmax(logits, dim=1)

        return probabilities
