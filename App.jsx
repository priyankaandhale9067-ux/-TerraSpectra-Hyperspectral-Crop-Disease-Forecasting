import React, { useState } from 'react';
import DeckGL from '@deck.gl/react';
import { GeoJsonLayer } from '@deck.gl/layers';
import { Map } from 'react-map-gl/maplibre';
import 'maplibre-gl/dist/maplibre-gl.css';

const INITIAL_VIEW_STATE = {
  longitude: 73.8599,
  latitude: 18.5172,
  zoom: 15,
  pitch: 45,
  bearing: 0
};

// Free, reliable OpenStreetMap raster style for MapLibre (no API key needed)
const OSM_MAP_STYLE = {
  version: 8,
  sources: {
    osm: {
      type: 'raster',
      tiles: ['https://openstreetmap.org{z}/{x}/{y}.png'],
      tileSize: 256,
      attribution: '&copy; OpenStreetMap Contributors'
    }
  },
  layers: [
    {
      id: 'osm-tiles',
      type: 'raster',
      source: 'osm',
      minzoom: 0,
      maxzoom: 19
    }
  ]
};

export default function App() {
  const [geoData, setGeoData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setLoading(true);
    setErrorMsg('');
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://127.0.0', {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }
      const data = await response.json();
      setGeoData(data);
    } catch (error) {
      console.error('Inference failed:', error);
      setErrorMsg('Backend unreachable or failed. Check FastAPI terminal on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  const layers = [
    geoData && new GeoJsonLayer({
      id: 'disease-heatmap',
      data: geoData,
      pointRadiusMinPixels: 7,
      getFillColor: (d) =>
        d.properties.risk_level === 2
          ? [255, 0, 0, 220]     // Red: Severe Fungal Blight
          : [255, 165, 0, 220]  // Orange: Early Chemical Stress
    })
  ].filter(Boolean);

  return (
    <div style={{ position: 'fixed', inset: 0, width: '100vw', height: '100vh', overflow: 'hidden' }}>
      {/* Control Panel Overlay */}
      <div style={{
        position: 'absolute', top: 20, left: 20, zIndex: 10,
        background: 'rgba(15, 23, 42, 0.92)', color: '#fff',
        padding: '18px', borderRadius: '10px', fontFamily: 'sans-serif',
        boxShadow: '0 4px 20px rgba(0,0,0,0.4)', minWidth: '260px'
      }}>
        <h3 style={{ margin: '0 0 12px 0' }}>🛰️ TerraSpectra AI</h3>
        <input type="file" accept=".tif,.tiff" onChange={handleFileUpload} />
        {loading && <p style={{ color: '#38bdf8', marginTop: '10px' }}>Analyzing 200+ spectral bands...</p>}
        {errorMsg && <p style={{ color: '#f87171', marginTop: '10px', fontSize: '13px' }}>{errorMsg}</p>}
        {geoData && (
          <div style={{ marginTop: '12px', fontSize: '14px' }}>
            <p style={{ margin: '4px 0', color: '#4ade80' }}>
              Detected <strong>{geoData.features.length}</strong> stressed zones
            </p>
            <p style={{ margin: '4px 0', fontSize: '12px', color: '#cbd5e1' }}>
              🟠 Orange: Early Chemical Stress<br />
              🔴 Red: Severe Fungal Blight
            </p>
          </div>
        )}
      </div>

      {/* 3D GIS Map */}
      <DeckGL
        initialViewState={INITIAL_VIEW_STATE}
        controller={true}
        layers={layers}
        style={{ width: '100%', height: '100%' }}
      >
        <Map mapStyle={OSM_MAP_STYLE} />
      </DeckGL>
    </div>
  );
}
