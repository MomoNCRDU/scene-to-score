import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from . import MUSIC, SCENE_MODEL, SPLITS, TARGETS, EMOTIONS
from .models import MusicPredictor, load_scene, scene_probabilities
from .preprocess import load_music, scene_split


def regression_metrics(true, pred):
    error = np.asarray(true) - np.asarray(pred)
    return {
        "valence_mae": round(float(np.abs(error[:, 0]).mean()), 4),
        "arousal_mae": round(float(np.abs(error[:, 1]).mean()), 4),
        "overall_mae": round(float(np.abs(error).mean()), 4),
        "overall_rmse": round(float(np.sqrt(np.square(error).mean())), 4),
    }


def genre_metrics(true, pred, genres):
    labels = np.unique(true)
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(
            recall_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "evaluated_genres": [genres[i] for i in labels],
        "genres_without_test_examples": [
            g for i, g in enumerate(genres) if i not in labels
        ],
    }


def music_evaluation(run, save=False, smoke=None):
    predictor = MusicPredictor(run)
    deam, fma = load_music(run, predictor.seconds)
    dt, ft = deam[deam.split == "test"].copy(), fma[fma.split == "test"].copy()
    va, _ = predictor.predict(dt[predictor.columns].to_numpy(dtype=np.float32))
    _, gp = predictor.predict(ft[predictor.columns].to_numpy(dtype=np.float32))
    gt = ft.genre.map({g: i for i, g in enumerate(predictor.genres)}).to_numpy(
        dtype=int
    )
    truth = dt[TARGETS].to_numpy()
    baseline = deam.loc[deam.split == "training", TARGETS].mean().to_numpy()
    if smoke is None:
        smoke = json.loads((run / "metrics.json").read_text())["smoke_subset"]
    metrics = {
        "deam": regression_metrics(truth, va),
        "deam_mean_baseline": regression_metrics(truth, baseline),
        "fma": genre_metrics(gt, gp, predictor.genres),
        "counts": {
            name: {s: int((df.split == s).sum()) for s in SPLITS}
            for name, df in (("deam", deam), ("fma", fma))
        },
        "genre_to_id": {g: i for i, g in enumerate(predictor.genres)},
        "seconds": predictor.seconds,
        "smoke_subset": bool(smoke),
    }
    if save:
        dt = dt[["sample_id", "song_id", "audio_path", *TARGETS]].rename(
            columns={"valence_mean": "true_valence", "arousal_mean": "true_arousal"}
        )
        dt[["pred_valence", "pred_arousal"]] = va
        ft = ft[["sample_id", "song_id", "audio_path", "genre"]].copy()
        ft["pred_genre"] = [predictor.genres[i] for i in gp]
        dt.to_csv(run / "deam_test_predictions.csv", index=False)
        ft.to_csv(run / "fma_test_predictions.csv", index=False)
        (run / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    return metrics


def js_divergence(p, q):
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    kl = lambda a: np.sum(
        np.where(a > 0, a * np.log(np.clip(a, 1e-12, 1) / np.clip(m, 1e-12, 1)), 0),
        axis=1,
    )
    return 0.5 * (kl(p) + kl(q))


def scene_metrics(true, pred):
    pred = np.clip(pred.astype(np.float64), 1e-9, 1)
    pred /= pred.sum(axis=1, keepdims=True)
    dominant, ordered = true.argmax(1), np.argsort(-pred, axis=1)
    return {
        "js_divergence": float(js_divergence(true, pred).mean()),
        "total_variation_distance": float(0.5 * np.abs(true - pred).sum(1).mean()),
        "top1_accuracy": float((ordered[:, 0] == dominant).mean()),
        "top3_accuracy": float(
            np.any(ordered[:, :3] == dominant[:, None], axis=1).mean()
        ),
        "cross_entropy": float((-true * np.log(pred)).sum(1).mean()),
    }


def scene_evaluation(path, limit=0):
    model, mean, std = load_scene(path)
    _, x, y = scene_split("test", limit)
    return {
        "test_count": len(y),
        **scene_metrics(y, scene_probabilities(model, x, mean, std)),
    }


def plot_history(run):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = pd.read_csv(run / "training_history.csv")
    columns = [c for c in history if c != "epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, names, title in zip(
        axes,
        (
            [c for c in columns if c.startswith("train")],
            [c for c in columns if not c.startswith("train")],
        ),
        ("Training loss", "Validation metrics"),
    ):
        for name in names:
            ax.plot(history.epoch, history[name], label=name.replace("_", " "))
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "training_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        action="store_true",
        help="Evaluate the scene model instead of the music model",
    )
    parser.add_argument(
        "--model", type=Path, help="Music run directory or scene checkpoint"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Save training curves in the run directory"
    )
    args = parser.parse_args()
    metrics = (
        scene_evaluation(args.model or SCENE_MODEL)
        if args.scene
        else music_evaluation(args.model or MUSIC)
    )
    print(json.dumps(metrics, indent=2))
    if args.plot:
        plot_history(
            (args.model or SCENE_MODEL).parent if args.scene else args.model or MUSIC
        )


if __name__ == "__main__":
    main()
