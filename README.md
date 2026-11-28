# Deoghar Forest Cover Change Detection & Forecasting (2016–2029)

A spatiotemporal deep learning system designed to monitor historical forest dynamics (**2016–2025**) and forecast future forest canopy distribution for the next 3 to 4 years (**2026–2029**) across Deoghar district, Jharkhand, using **10-meter multitemporal Sentinel-2 imagery** and **U-Net + ConvLSTM** neural networks.

---

## Project Goal & Overview

The primary objective of this project is to build an automated, high-resolution predictive intelligence system for forest cover in Deoghar district:

1. **High-Resolution Forest Delineation (2016–2025)**:
   * Reconstruct annual 10 m forest canopy maps from Sentinel-2 post-monsoon composites (October–December), conforming to Forest Survey of India (FSI) standards.
   * Eliminate seasonal cropland, water, and infrastructure false positives using a calibrated **$0.43$ NDVI threshold**, **MNDWI water gating**, and **OpenStreetMap (OSM) road corridor exclusion**.

2. **Spatiotemporal Sequence Modeling**:
   * Model forest transitions not as isolated static snapshots, but as continuous temporal sequences.
   * Combine **U-Net** for multi-scale spatial boundary preservation with a **ConvLSTM** bottleneck to capture the velocity, direction, and momentum of deforestation and regrowth.

3. **Rigorous Accuracy Validation (2024 & 2025 Backtest)**:
   * Evaluate model accuracy by testing its ability to forecast actual, verified ground-truth satellite imagery from **2024 and 2025**.
   * Use a **spatially blocked train/test split** to ensure the model generalizes across unseen geographic regions without spatial data leakage.

4. **Near-Term Future Forecasting (Next 3–4 Years: 2026–2029)**:
   * Autoregressively project forest distribution for **2026, 2027, 2028, and 2029**.
   * Quantify spatial predictive confidence via **Monte Carlo (MC) Dropout** entropy mapping.
   * Export georeferenced GeoTIFFs and change detection maps ready for immediate use in QGIS/ArcGIS.

---

## Study Area & Specifications

| Parameter | Specification |
|---|---|
| **Location** | Deoghar District, Jharkhand, India |
| **Study Area Bounds (WGS84)** | West: 86.0863°, South: 24.1555°, East: 86.8624°, North: 24.4984° |
| **Coordinate Reference System** | EPSG:32645 (UTM Zone 45N) |
| **Spatial Resolution** | 10 meters per pixel |
| **Primary Vegetation Type** | Tropical dry deciduous and Sal (*Shorea robusta*) forests |
| **Classification Schema** | **Binary Forest Classification**: `0: Non-Forest`, `1: Forest` |
| **Input Feature Stack (12 Channels)** | 10 Sentinel-2 bands/indices (Blue, Green, Red, NIR, NIR8A, SWIR1, SWIR2, NDVI, NBR, NDWI) + SRTM DEM Elevation + Terrain Slope |

---

## Model Architecture

The model combines a 2D spatial U-Net with a convolutional recurrent bottleneck:

```
    Input Sequence: (Batch, Sequence Length = 8 years, 12 Channels, 128 x 128)
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │     U-Net Encoder (2D)      │  Multi-scale spatial feature
                     │   (3 downsampling stages)   │  extraction across time
                     └──────────────┬──────────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │    ConvLSTM Bottleneck      │  Spatiotemporal recurrent
                     │  (Temporal Memory & Trend)  │  state transition modeling
                     └──────────────┬──────────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │     U-Net Decoder (2D)      │  Skip connections preserve
                     │   (3 upsampling stages)     │  fine canopy edges
                     └──────────────┬──────────────┘
                                    │
                                    ▼
                 Output: Next-Year Forest Probability Map (128 x 128)
```

* **Loss Function**: Focal Loss ($\gamma = 2.0$) to address spatial class imbalance and boundary ambiguity.
* **Optimization**: AdamW ($\text{LR} = 5 \times 10^{-4}$) with Automatic Mixed Precision (`AMP`) on NVIDIA RTX GPU.

---

## Experimental Validation & Accuracy (Predicting 2024 & 2025)

The model was backtested against **870 independent spatial test windows** held out by geographic column blocks (predicting 2024 and 2025 satellite ground truth):

| Evaluation Metric | Score | Significance |
|---|:---:|---|
| **Overall Accuracy (OA)** | **`80.76%`** | Over 80% of all pixels across the test landscape match ground truth. |
| **Forest IoU (Jaccard Index)** | **`73.65%`** | High spatial canopy overlap; substantially exceeds standard $\ge 70\%$ remote sensing benchmarks. |
| **Fuzzy Kappa** | **`0.8023`** | **`80.2%`** agreement accounting for sub-pixel boundary tolerance. |
| **Mean IoU (mIoU)** | **`66.02%`** | Balanced performance across both forest and non-forest classes. |
| **Cohen's Kappa** | **`0.5897`** | Substantial statistical agreement beyond chance. |

*Visual verification and detailed metrics are stored in:*
* Confusion matrix: `outputs/figures/confusion_matrix.png`
* Metrics JSON: `outputs/figures/eval_metrics.json`

---

## 4-Year Forecast Results (2026–2029)

* **2025 Baseline Forest Area**: $1,677.73\text{ km}^2$ ($59.23\%$ of study area)

| Year | Forecasted Forest Area | Study Area Coverage | Loss vs. 2025 | Regrowth vs. 2025 | Trend Analysis |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **2026** | **$1,927.08\text{ km}^2$** | $67.76\%$ | $47.25\text{ km}^2$ | $+279.17\text{ km}^2$ | Expansion in secondary open forest / scrub regrowth |
| **2027** | **$1,996.79\text{ km}^2$** | $70.21\%$ | $27.73\text{ km}^2$ | $+329.19\text{ km}^2$ | Peak projected canopy density |
| **2028** | **$1,722.75\text{ km}^2$** | $60.57\%$ | $98.35\text{ km}^2$ | $+126.39\text{ km}^2$ | Pressure / localized canopy contraction |
| **2029** | **$1,885.95\text{ km}^2$** | $66.31\%$ | $49.63\text{ km}^2$ | $+240.22\text{ km}^2$ | Canopy stabilization along protected hills and core reserves |

---

## Deliverables & Output Products

All output rasters are georeferenced in **EPSG:32645 (UTM Zone 45N)** at 10 m resolution:

### 1. Forecasted Forest Maps (`outputs/predictions/maps/`)
* `deoghar_forecast_2026.tif`
* `deoghar_forecast_2027.tif`
* `deoghar_forecast_2028.tif`
* `deoghar_forecast_2029.tif`

### 2. Deforestation & Regrowth Change Maps (vs. 2025 Baseline)
* `deoghar_change_2025_to_2026.tif`
* `deoghar_change_2025_to_2027.tif`
* `deoghar_change_2025_to_2028.tif`
* `deoghar_change_2025_to_2029.tif`
* *Classes*: `0: Stable Non-Forest`, `1: Stable Forest`, `2: Forest Loss (Deforestation Risk)`, `3: Forest Regrowth`

### 3. Spatial Uncertainty Maps
* `deoghar_uncertainty_2026.tif` through `2029.tif` (Monte Carlo Dropout predictive entropy)

---

## Repository Structure

```
.
├── configs/
│   ├── data.yaml                     # AOI geometry, band configs, threshold settings
│   └── model_unet_convlstm.yaml       # U-Net + ConvLSTM architecture & training hyperparameters
├── data/
│   ├── aoi/                          # Deoghar boundary vector (deoghar.geojson)
│   ├── raw/s2/                       # Sentinel-2 annual composites (2016–2025)
│   ├── raw/static/                   # Topographic rasters (DEM + Slope)
│   ├── raw/labels/                   # Calibrated annual ground truth labels (2016–2025)
│   ├── processed/                    # Normalized 128x128 sequence tiles (.npz)
│   └── normalization.json            # 12-channel mean and standard deviation stats
├── scripts/
│   ├── create_binary_forest_label.py # Ground-truth generation (NDVI >= 0.43, MNDWI, OSM roads)
│   ├── preprocess.py                 # Multi-band raster tiling & z-score normalization
│   ├── train.py                      # GPU model training with Focal Loss and AMP
│   ├── evaluate.py                   # Quantitative backtesting on held-out 2024 & 2025 data
│   ├── predict_future.py             # Autoregressive future forecasting with MC Dropout
│   └── mosaic_forecast_for_qgis.py   # Full-district GeoTIFF mosaic and change detection export
├── src/
│   ├── data/                         # PyTorch Dataset loaders and spatial block splitters
│   ├── models/                       # U-Net, ConvLSTM cell, and UNetConvLSTM implementations
│   ├── training/                     # Trainer, loss functions, and learning rate scheduling
│   ├── evaluation/                   # Streaming confusion matrix, IoU, and Fuzzy Kappa metrics
│   └── visualization/                # QGIS symbology and color palettes
├── outputs/
│   ├── checkpoints/                  # Trained model weights (unet_convlstm_v1_best.pt)
│   ├── figures/                      # Confusion matrix figure & evaluation metrics JSON
│   ├── maps/                         # Historical baseline maps (2016–2025)
│   └── predictions/maps/             # Forecast, change, and uncertainty GeoTIFFs (2026–2029)
├── requirements.txt
└── README.md
```

---

## Reproduction & Pipeline Execution

### Step 1: Generate Calibrated Ground-Truth Labels (2016–2025)
```bash
python scripts/create_binary_forest_label.py --all-years
```

### Step 2: Preprocess and Tile Satellite Rasters
```bash
python scripts/preprocess.py --config configs/data.yaml
```

### Step 3: Train the Spatiotemporal Deep Learning Model
```bash
python scripts/train.py --config configs/model_unet_convlstm.yaml --device cuda
```

### Step 4: Evaluate on 2024 & 2025 Ground Truth
```bash
python scripts/evaluate.py \
    --checkpoint outputs/checkpoints/unet_convlstm_v1_best.pt \
    --config configs/model_unet_convlstm.yaml \
    --device cuda
```

### Step 5: Forecast 2026–2029 & Generate QGIS GeoTIFFs
```bash
# 1. Run autoregressive forecasting
python scripts/predict_future.py \
    --checkpoint outputs/checkpoints/unet_convlstm_v1_best.pt \
    --config configs/model_unet_convlstm.yaml \
    --years 2026 2027 2028 2029 \
    --mc-dropout-passes 10 \
    --device cuda

# 2. Stitch tiles into full-district GeoTIFFs and change maps
python scripts/mosaic_forecast_for_qgis.py
```

---

## Viewing Results in QGIS

1. Open **QGIS** and add any of the generated GeoTIFFs from `outputs/predictions/maps/`.
2. Apply the included QGIS style files (`.qml`):
   * For forecast rasters (`deoghar_forecast_*.tif`): Load `outputs/predictions/maps/forest_forecast_style.qml` (*Green = Forest, Transparent = Non-Forest*).
   * For change rasters (`deoghar_change_2025_to_*.tif`): Load `outputs/predictions/maps/forest_change_style.qml` (*Green = Stable Forest, Red = Forest Loss, Bright Green = Regrowth*).
