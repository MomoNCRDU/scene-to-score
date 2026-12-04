# Experiment Results

- `music/`: completed joint DEAM/FMA model, fitted scalers, training history, audit, test predictions, usable-data manifest, audio feature cache and training curves.
- `scene/`: completed Video2Reaction scene checkpoint, metrics, test predictions and training curves.
- `catalog/`: predictions for the usable audio tracks and model/catalog identity information. This is the demo's recommendation library, not a separate test set.
- `deam_reference.csv`: original DEAM test IDs retained to verify the legacy song-level split.
- `deam_baseline.json`: original DEAM-only model results for reference.

Run `python -m src.evaluate --plot` to reevaluate the saved music model and plot its training history. Run `python -m src.evaluate --scene --plot` for the scene model. Neither command retrains the models or overwrites the saved checkpoints.
