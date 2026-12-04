# Scene2Score

Scene2Score recommends music for a video based on its emotional tone. Upload a clip, choose a matching or contrasting soundtrack, preview a track, and export the video with new audio.

## Quick Start

See [SETUP.md](SETUP.md) for installation and dataset preparation. From the project directory, with the trained models and catalog available:

```bash
python -m src.demo
```

Open <http://127.0.0.1:7860>. Upload an MP4 (up to 120 seconds), select **Match** or **Contrast**, click **Analyze**, select a track, and click **Generate Video**. Use **Add Music** to expand the library.

DEAM and FMA Medium are included by default. No `--with-fma` flag is needed.

## Project Structure

```text
scene-to-score/
├── README.md
├── SETUP.md
├── ATTRIBUTION.md
├── requirements.txt
├── src/
│   ├── preprocess.py   # Data loading, splits, deduplication and features
│   ├── models.py       # Scene and joint music models
│   ├── train.py        # Model training
│   ├── evaluate.py     # Held-out evaluation and training curves
│   ├── inference.py    # Catalog, soundtrack ranking and AV processing
│   └── demo.py         # Gradio UI
├── results/            # Trained checkpoints, predictions and plots
│   ├── music/
│   ├── scene/
│   ├── catalog/
│   └── deam_reference.csv
├── data/               # Local datasets and feature cache (not tracked by Git)
├── models/             # Pretrained ViT encoder
├── notebooks/          # Example notebook
└── examples/           # Sample video and generated videos
```

## Method

- **Video:** ViT visual features are summarized and classified by an MLP into 21 Video2Reaction audience-reaction categories.
- **Music:** 63 audio features from 30-second clips feed a shared MLP. One head predicts DEAM valence and arousal; the other predicts 16 top-level FMA genres.
- **Recommendation:** a predefined mapping converts scene reactions to valence–arousal coordinates. Tracks are ranked by emotional distance. Contrast reverses the target valence. Genre is displayed but not used as a fake emotion label.

## Commands

| Task | Command |
| --- | --- |
| Audit datasets (no training) | `python -m src.train --audit-only` |
| Small development run | `python -m src.train --quick` |
| Train joint music model | `python -m src.train --epochs 80` |
| Evaluate music model | `python -m src.evaluate --plot` |
| Generate music catalog | `python -m src.inference` |
| Predict one song | `python -m src.inference --song data/fma_medium/000/000002.mp3` |
| Check catalog | `python -m src.demo --check-catalog` |
| Launch the demo | `python -m src.demo` |

The default scene and music checkpoints already exist in the provided project. To retrain without overwriting them, use a new output directory (see [SETUP.md](SETUP.md)). The scene model does not need retraining when adding music.

## Results

The completed joint run uses the following successfully processed samples after metadata-based overlap filtering and audio validation:

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| DEAM | 1,213 | 262 | 262 | 1,737 |
| FMA Medium | 16,698 | 2,157 | 1,975 | 20,830 |
| Total | 17,911 | 2,419 | 2,237 | 22,567 |

| Task | Held-out result |
| --- | ---: |
| DEAM mean absolute error | 0.7356 |
| DEAM RMSE | 0.9250 |
| DEAM mean-only baseline MAE | 1.0593 |
| FMA accuracy | 58.33% |
| FMA balanced accuracy | 32.41% |
| FMA macro F1 | 31.13% |
| Scene top-1 accuracy | 50.00% |
| Scene top-3 accuracy | 91.16% |
| Scene Jensen–Shannon divergence | 0.151629 |

See [music metrics](results/music/metrics.json), [scene metrics](results/scene/metrics.json), [music training curves](results/music/training_curves.png) and [scene training curves](results/scene/training_curves.png) for details. Metrics describe the completed run, not a claim that the FMA dataset improved the original DEAM model.

## Limitations

FMA's official splits are preserved. Known cross-dataset overlap is filtered using normalized artist and track names; this is not a full audio-fingerprint check. The original DEAM song-level split is retained, with an optional stricter artist-disjoint mode. The FMA test set covers 14 of 16 genres after filtering. Scalers are fitted on training data only.

The scene-to-music mapping is a heuristic, not a model trained on video/soundtrack pairs. Catalog recommendations include tracks from all usable splits and are not an independent test of soundtrack suitability. The local ViT checkpoint lacks pretrained pooler weights, which are initialized when the demo loads it. New-video features must be validated against the original Video2Reaction encoder before interpreting demo predictions as reliable.

See [ATTRIBUTION.md](ATTRIBUTION.md) for sources, licensing considerations and AI assistance.
