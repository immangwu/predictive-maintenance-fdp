# Predictive Maintenance FDP

A teaching-oriented Streamlit app that walks through an audio-based predictive
maintenance pipeline on the MIMII industrial sound dataset — from raw `.wav`
files to anomaly detection and Remaining Useful Life (RUL) estimation.

## Pages

1. **`app_preprocess.py`** — Audio Preprocessing Pipeline Visualizer. Upload a
   single `.wav` and step through: load audio → STFT spectrogram →
   Mel-spectrogram → normalization → patch segmentation → build `X`/`y` →
   save `.npy` → normal-vs-abnormal comparison.
2. **`pages/2_Bulk_Preprocess.py`** — batch-processes an entire
   `normal/`/`abnormal/` dataset folder into `X_train` / `X_test` / `y_test`.
3. **`pages/3_AI_Training.py`** — trains an anomaly-detection autoencoder
   (Dense MLP or PCA baseline) on normal-only patches and evaluates
   reconstruction error on held-out data.
4. **`pages/4_RUL_Analysis.py`** — converts anomaly scores into a Health
   Index, fits degradation curves, and estimates Remaining Useful Life.

`preprocess_utils.py` holds the shared STFT/Mel/normalize/patch pipeline used
by pages 2 and 3. `Dense_Autoencoder_MIMII_fan.pkl` is a pretrained model that
page 3 can optionally load.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app_preprocess.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (already done if you're reading this from there).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in, and click
   **New app**.
3. Pick this repo/branch, set the main file path to `app_preprocess.py`, and
   deploy. Streamlit Cloud installs everything from `requirements.txt`
   automatically.

## Data

The MIMII fan-sound dataset (`normal/`/`abnormal/` `.wav` files) used by
page 2's default path is **not** included in this repo due to its size.
Either upload `.wav` files directly through the app's file uploader, or point
page 2's "Dataset root folder path" at a local copy of the dataset.
