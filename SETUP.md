# Setup and Usage

## 1. Install dependencies

Python 3.11 is recommended. On the original Mac, the `cs` Conda environment is already configured:

```bash
cd "$HOME/Desktop/372 Final"
conda activate cs
```

For a new environment:

```bash
conda create -n scene2score python=3.11 -y
conda activate scene2score
python -m pip install -r requirements.txt
```

Install FFmpeg separately (for example, `brew install ffmpeg` on macOS or your system's package manager). Verify with `ffmpeg -version`. The requirements file records the versions tested in the existing environment; use platform-compatible PyTorch wheels if needed.

## 2. Prepare data and models

The datasets are large and are not included in Git. The local project already contains them. For a fresh copy, obtain the datasets from the links in [ATTRIBUTION.md](ATTRIBUTION.md) and use this layout:

```text
data/
  music/                  # DEAM extracted audio and annotations
    metadata/             # metadata_2013.csv, metadata_2014.csv, metadata_2015.csv
  fma_medium/             # 000/000002.mp3, ...
  fma_metadata/tracks.csv # Extract from official fma_metadata.zip
  video2reaction/         # train.json, val.json, test.json
                           # corresponding *_vit_bert-base-uncased_clap_general_hubert_large.pt
  processed/deam_audio_features.csv  # Existing cache, optional for training
models/
  vit_encoder/            # Local ViT encoder and image processor (optional if online)
results/
  deam_reference.csv      # Original DEAM test-ID reference; keep it with the project
```

The DEAM loader uses the static `static_annotations_averaged_songs_1_2000.csv` file and numbered audio files under `data/music/`. FMA and DEAM must remain separate because their numeric track IDs overlap. The original DEAM test reference is required to verify the split before training. The FMA loader uses the official `set/subset`, `set/split` and `track/genre_top` fields, not a random split.

For scene training or evaluation, use the supplied Video2Reaction JSON and precomputed PyTorch feature release (the current dataset may also provide other formats). To evaluate or regenerate the catalog of a completed music run, keep its audio feature caches. A fresh run can extract missing features from the original audio.

If `models/vit_encoder/` is missing, the demo attempts to download `google/vit-base-patch16-224`. For offline usage, retain the local encoder.

## 3. Run the existing project

```bash
python -m src.demo --check-catalog
python -m src.demo
```

No training is necessary when `results/music/` and `results/scene/scene.pt` contain trained models and `results/catalog/` contains the corresponding catalog. Open `http://127.0.0.1:7860`. Stop the server with Ctrl+C.

## 4. Train and evaluate

Check that the datasets and splits are valid:

```bash
python -m src.train --audit-only
```

Train DEAM + FMA together (default; FMA is always included):

```bash
python -m src.train --epochs 80
```

The default output is `results/music/`. If its checkpoint already exists, the script refuses to overwrite it. Use a new directory for another experiment:

```bash
python -m src.train --epochs 80 --output results/music_new
python -m src.evaluate --model results/music_new --plot
python -m src.inference --model results/music_new --output results/catalog_new
python -m src.demo --model results/music_new --catalog results/catalog_new
```

Feature caches are reused where possible. The initial full FMA feature extraction can take a long time. The validation split is used for early stopping; the test split is evaluated after model selection.

Use `--strict-deam-artist` with audit and training for a stricter experiment that removes artist overlap within the original DEAM splits. The fixed DEAM test songs remain unchanged.

For a small development run (one epoch by default):

```bash
python -m src.train --quick --output results/music_quick
python -m src.inference --model results/music_quick --output results/catalog_quick --allow-smoke-model
python -m src.demo --model results/music_quick --catalog results/catalog_quick --allow-smoke-model
```

Smoke-test models are explicitly marked; do not use their metrics as final results.

The scene model can be trained separately if necessary:

```bash
python -m src.train --scene --epochs 60
python -m src.evaluate --scene --plot
```

The default scene checkpoint is `results/scene/scene.pt`. To keep the existing trained model, use `--output results/scene_new` on training and `--model results/scene_new/scene.pt` on evaluation. To launch with that scene model, use `python -m src.demo --scene-model results/scene_new/scene.pt`.

## 5. Generate a catalog or run inference

```bash
python -m src.inference
python -m src.inference --song data/fma_medium/000/000002.mp3
python -m src.inference --video examples/input.mp4
```

The default inference command scores every valid track in the trained run using saved features. It writes `results/catalog/music_predictions_all.csv` and `music_catalog.json`. If the checkpoint changes or the catalog is missing, rebuild it before starting the demo. The model and scaler hashes are verified at startup.

Use `python -m src.inference --all-scenes` to additionally rank music for all Video2Reaction clips. This is optional and more time-consuming. The exported videos from the demo are saved in `examples/outputs/`.

The optional `notebooks/quickstart.ipynb` runs the audit and evaluates the saved music model. To use it in a new environment, install Jupyter with `python -m pip install jupyter`.

## Troubleshooting

- **No completed model:** use the existing checkpoint or train a new one first.
- **Catalog mismatch:** regenerate with `python -m src.inference`, using the same `--model` and catalog directory selected in the demo.
- **Missing audio:** verify the dataset folder layout above; do not combine the two audio directories.
- **FFmpeg not found:** install FFmpeg and make sure it is on your PATH.
- **Port in use:** `python -m src.demo --port 7861`.
