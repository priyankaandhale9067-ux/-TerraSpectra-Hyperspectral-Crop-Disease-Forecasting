# 🛰️ TerraSpectra: Hyperspectral Crop Disease Forecasting

**TerraSpectra** is an end-to-end Precision Agriculture and Geospatial Computer Vision platform designed to detect crop diseases **weeks before visible symptoms appear**. 

While traditional RGB or standard NDVI satellite monitoring only flags stress after leaves turn yellow or brown, TerraSpectra analyzes **200+ hyperspectral light bands** to detect subtle biochemical changes in plant chlorophyll reflection—enabling hyper-targeted, preventative intervention.

---

## ✨ Key Features

* **Geospatial Data Pipeline (`Rasterio` & `PCA`):** Ingests multi-band hyperspectral satellite cubes (`.tif` / `.h5`), standardizes spectral signatures, and applies Principal Component Analysis (PCA) to compress 200+ bands into high-variance components.
* **Hybrid 3D-CNN + Vision Transformer (`PyTorch`):** Combines 3D Convolutional layers (extracting localized spatial-spectral textures) with a Vision Transformer encoder (modeling long-range correlations across distant light wavelengths).
* **Memory-Safe Raster Tiling API (`FastAPI`):** Slices massive farm rasters into overlapping patches for batched GPU/CPU inference and converts stressed pixel indices back into real-world GPS coordinates (GeoJSON).
* **3D GIS Heatmap Dashboard (`React` & `Deck.gl`):** Interactive 3D satellite map rendering color-coded disease risk zones (*Healthy*, *Early Chemical Stress*, *Severe Fungal Blight*) directly over farm topography.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning** | PyTorch, 3D-CNN, Vision Transformer (ViT), Scikit-Learn |
| **Geospatial Processing** | Python, Rasterio, GDAL, NumPy |
| **Backend & Inference** | FastAPI, Uvicorn, GeoJSON |
| **Frontend & Visualization** | React (Vite), Deck.gl, MapLibre GL |

---

## 📂 Project Structure

```text
terraspectra/
├── backend/
│   ├── data/                  # Hyperspectral .tif / .h5 satellite cubes
│   ├── pipeline.py            # Rasterio ingestion, PCA reduction & 3D patch extraction
│   ├── model.py               # Hybrid 3D-CNN + Vision Transformer architecture
│   ├── train.py               # Model training and validation script
│   ├── main.py                # FastAPI tiling inference server
│   └── requirements.txt       # Python dependencies
├── frontend/
│   ├── src/
│   │   └── App.jsx            # React + Deck.gl 3D GIS interface
│   └── package.json           # Node dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.9+
* Node.js 18+
* CUDA-enabled GPU (optional, recommended for faster inference)

### 1. Backend Setup
```bash
# Clone the repository
git clone https://github.com
cd terraspectra/backend

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the FastAPI inference server
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000` (interactive docs at `http://localhost:8000/docs`).

### 2. Frontend Setup
```bash
# Open a new terminal and navigate to the frontend directory
cd terraspectra/frontend

# Install dependencies
npm install

# Start the development server
npm run dev
```
Open the local URL shown in your terminal (typically `http://localhost:5173`) to launch the GIS dashboard.

---

## 🧪 Usage

1. Launch both the FastAPI backend and React frontend servers.
2. Open the **TerraSpectra AI** dashboard in your browser.
3. Upload a multi-band hyperspectral `.tif` file via the top-left control panel.
4. View the detected early-stage stress and fungal blight hotspots overlaid on the 3D map.

---

## 🗺️ Roadmap

- [x] Hyperspectral GeoTIFF ingestion & PCA dimensionality reduction
- [x] Hybrid 3D-CNN + Vision Transformer PyTorch model
- [x] FastAPI batched tiling inference endpoint with GeoJSON output
- [x] Interactive 3D Deck.gl heatmap visualization
- [ ] Historical timeline slider for multi-week spectral progression
- [ ] Acreage-at-risk analytics sidebar and automated alert exports

---

## 📄 License
This project is licensed under the MIT License.
