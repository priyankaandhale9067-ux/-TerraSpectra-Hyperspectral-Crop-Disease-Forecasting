
import torch
from model import TerraSpectraHybrid

# Create the model
model = TerraSpectraHybrid(
    spectral_bands=30,
    patch_size=15,
    num_classes=3
)

# Create sample hyperspectral input
x = torch.randn(2, 1, 30, 15, 15)

# Test model output
output = model(x)

print("Output shape:", output.shape)

# Test prediction probabilities
probabilities = model.predict_proba(x)

print("Probabilities:", probabilities)
print("Probability sums:", probabilities.sum(dim=1))