# Alangdarreh Hyrcanian Forest Degradation Monitoring & XAI

Reproducible geospatial pipeline for canopy cover change detection and degradation susceptibility mapping in **Alangdarreh Hyrcanian Forest** (Golestan, Iran) using Sentinel-2 time series, SRTM topography, XGBoost, and SHAP explainability.

## Repository Structure
- `gee/sentinel2_composite_indices.js` — Google Earth Engine script for SCL cloud/shadow masking, multi-temporal composites, spectral indices (NDVI, EVI, NDRE, NDMI), temporal deltas, and SRTM topographic covariates.
- `notebooks/02_xgboost_roc_cm_shap.py` — Python pipeline for XGBoost multi-class modeling, ROC/AUC evaluation, normalized confusion matrix, SHAP Beeswarm interpretation (Class 0: High Loss / Degradation), and zonal summary statistics.
- `figures/` — Publication-ready 300 dpi figures (ROC/CM, SHAP beeswarm, and spatial maps).
- `requirements.txt` — Python dependencies.

## Key Features & Methodology
1. **Cloud & Shadow Masking:** Sentinel-2 Level-2A `SCL` band filtering (shadows, medium/high cloud probability, cirrus, snow/ice).
2. **Spectral Indices & Deltas:** Multi-temporal composites of NDVI, EVI, NDRE, and NDMI plus pixel-wise temporal deltas (`dNDVI`, `dEVI`, `dNDRE`, `dNDMI`).
3. **Topographic Covariates:** Elevation and slope derived from SRTM.
4. **Modeling & Explainability:** Balanced multi-class `XGBClassifier` with per-class ROC curves, normalized confusion matrix, and `TreeExplainer` SHAP values for high-loss pixels.

## Usage
1. Run `gee/sentinel2_composite_indices.js` in Google Earth Engine and export the stacked GeoTIFF (`Alangdarreh_Forest_Stack.tif`) to Google Drive.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
