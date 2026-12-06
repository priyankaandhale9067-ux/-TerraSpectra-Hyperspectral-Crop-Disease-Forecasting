import rasterio
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def load_and_reduce_hyperspectral(tif_path: str, n_components: int = 30):
    # 1. Load 3D cube: shape (Bands, Height, Width) -> transpose to (Height, Width, Bands)
    with rasterio.open(tif_path) as src:
        cube = src.read().transpose(1, 2, 0)
        transform = src.transform  # Keep GPS coordinates for Deck.gl mapping

    H, W, B = cube.shape
    reshaped = cube.reshape(-1, B)

    # 2. Standardize & apply PCA to compress 200+ bands into 30
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(reshaped)
    
    pca = PCA(n_components=n_components)
    reduced_data = pca.fit_transform(scaled_data)
    
    reduced_cube = reduced_data.reshape(H, W, n_components)
    return reduced_cube, transform

def extract_patches(cube: np.ndarray, patch_size: int = 15):
    pad = patch_size // 2
    padded_cube = np.pad(cube, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    H, W, C = cube.shape
    
    patches = []
    coords = []
    for i in range(H):
        for j in range(W):
            patch = padded_cube[i:i+patch_size, j:j+patch_size, :]
            # PyTorch Conv3D expects shape: (Channels=1, Depth=Spectral, Height, Width)
            patch = np.expand_dims(patch.transpose(2, 0, 1), axis=0)
            patches.append(patch)
            coords.append((i, j))
            
    return np.array(patches, dtype=np.float32), coords