import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import rasterio
from rasterio.transform import from_origin

from pipeline import load_and_reduce_hyperspectral, extract_patches
from model import TerraSpectraHybrid


# ---------------------------------------------------------
# 1. Helper: Generate Synthetic Hyperspectral GeoTIFF & Labels
# ---------------------------------------------------------
def create_mock_hyperspectral_data(tif_path="data/sample_farm.tif", labels_path="data/sample_labels.npy"):
    """Creates a realistic 64x64x200 hyperspectral GeoTIFF and 3-class ground truth mask."""
    os.makedirs(os.path.dirname(tif_path), exist_ok=True)
    H, W, Bands = 64, 64, 200
    np.random.seed(42)

    # Simulate healthy vegetation spectral curve (high NIR, low Red)
    base_spectrum = np.linspace(0.1, 0.8, Bands) + np.sin(np.linspace(0, 6, Bands)) * 0.1
    cube = np.tile(base_spectrum, (H, W, 1)) + np.random.normal(0, 0.03, (H, W, Bands))
    labels = np.zeros((H, W), dtype=np.int64)  # 0 = Healthy

    # Inject Zone 1: Early Chemical Stress (Subtle chlorophyll drop in bands 40-80)
    cube[15:30, 15:30, 40:80] -= 0.12
    labels[15:30, 15:30] = 1

    # Inject Zone 2: Severe Fungal Blight (Strong spectral shift across bands 40-150)
    cube[38:52, 35:50, 40:150] -= 0.25
    labels[38:52, 35:50] = 2

    # Save as georeferenced GeoTIFF (Coordinates near Pune, Maharashtra)
    transform = from_origin(west=73.8567, north=18.5204, xsize=0.0001, ysize=0.0001)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=Bands,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(cube.transpose(2, 0, 1).astype(np.float32))

    np.save(labels_path, labels)
    print(f"Created mock hyperspectral GeoTIFF at {tif_path} and labels at {labels_path}")


# ---------------------------------------------------------
# 2. PyTorch Dataset Wrapper
# ---------------------------------------------------------
class HyperspectralDataset(Dataset):
    def __init__(self, patches: np.ndarray, labels: np.ndarray):
        self.X = torch.tensor(patches, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------
# 3. Main Training & Validation Loop
# ---------------------------------------------------------
def train_model():
    TIF_PATH = "data/sample_farm.tif"
    LABELS_PATH = "data/sample_labels.npy"
    MODEL_SAVE_PATH = "terraspectra_vit.pth"

    SPECTRAL_BANDS = 30
    PATCH_SIZE = 15
    NUM_CLASSES = 3
    BATCH_SIZE = 64
    EPOCHS = 15
    LEARNING_RATE = 1e-3

    # Generate mock data automatically if not present
    if not os.path.exists(TIF_PATH) or not os.path.exists(LABELS_PATH):
        create_mock_hyperspectral_data(TIF_PATH, LABELS_PATH)

    # Step 1: Load GeoTIFF & reduce 200 bands -> 30 via PCA
    print("Loading hyperspectral cube and running PCA...")
    reduced_cube, _ = load_and_reduce_hyperspectral(TIF_PATH, n_components=SPECTRAL_BANDS)

    # Step 2: Extract 3D patches & align with flattened pixel labels
    print("Extracting 3D spatial-spectral patches...")
    patches, _ = extract_patches(reduced_cube, patch_size=PATCH_SIZE)
    labels = np.load(LABELS_PATH).flatten()

    dataset = HyperspectralDataset(patches, labels)

    # 80/20 Train-Validation Split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Step 3: Initialize Hybrid 3D-CNN + ViT Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TerraSpectraHybrid on device: {device}")

    model = TerraSpectraHybrid(
        spectral_bands=SPECTRAL_BANDS,
        patch_size=PATCH_SIZE,
        num_classes=NUM_CLASSES,
        embed_dim=64,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # --- Training Phase ---
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        train_acc = (correct / total) * 100
        avg_train_loss = train_loss / total

        # --- Validation Phase ---
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.size(0)

        val_acc = (val_correct / val_total) * 100
        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

        # Save best model checkpoint
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print(f"\nTraining complete! Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Saved model weights to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()
