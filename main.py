# TerraSpectraHybrid inference API entry point.
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import tempfile
import shutil
from rasterio.transform import xy
from pipeline import load_and_reduce_hyperspectral, extract_patches
from model import TerraSpectraHybrid

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TerraSpectraHybrid().to(device)
# Uncomment once you train and save weights:
model.load_state_dict(torch.load("terraspectra_vit.pth", map_location=device))
model.eval()

@app.post("/predict")
async def predict_crop_health(file: UploadFile = File(...)):
    # Save uploaded raster temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    # Process raster & extract patches
    cube, transform = load_and_reduce_hyperspectral(tmp_path, n_components=30)
    patches, coords = extract_patches(cube, patch_size=15)

    # Batch inference (Tiling in chunks of 256 patches to prevent GPU OOM)
    predictions = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = torch.tensor(patches[i:i+batch_size]).to(device)
            logits = model(batch)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(preds)

    # Convert high-risk pixels (class 1 or 2) into GeoJSON points
    features = []
    for (row, col), risk_level in zip(coords, predictions):
        if risk_level > 0:  # Only send stressed/blight zones to keep payload light
            lon, lat = xy(transform, row, col)
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"risk_level": int(risk_level)}
            })

    return {"type": "FeatureCollection", "features": features}
