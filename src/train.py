import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import MUSIC, SCENE, RESULTS, EMOTIONS, FEATURES, SPLITS, TARGETS
from .models import (
    JointMusicMLP,
    SceneMLP,
    device,
    seed_everything,
    scene_probabilities,
)
from .preprocess import music_manifests, quick_subset, features_for, scene_split
from .evaluate import music_evaluation, scene_metrics


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def batches_forever(loader):
    while True:
        yield from loader


def train_music(args, out):
    if not args.audit_only and (out / "music_emotion_mlp.pt").exists():
        raise FileExistsError(f"Already trained: {out}. Use --output for a new run.")
    deam, fma, genres, audit = music_manifests(args.strict_deam_artist)
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "audit.json", audit)
    if args.quick:
        deam, fma = quick_subset(deam), quick_subset(fma, by_genre=True)
    pd.concat([deam, fma], ignore_index=True).to_csv(
        out / "selected_manifest.csv", index=False
    )
    deam, de = features_for(deam, out, args.seconds, extract=True)
    fma, fe = features_for(fma, out, args.seconds, extract=True)
    pd.DataFrame(de + fe, columns=["sample_id", "split", "error"]).to_csv(
        out / "audio_errors.csv", index=False
    )
    pd.concat([deam, fma], ignore_index=True).drop(columns=FEATURES).to_csv(
        out / "usable_manifest.csv", index=False
    )
    if set(fma.loc[fma.split == "training", "genre"]) != set(genres) or any(
        not (df.split == split).any() for df in (deam, fma) for split in SPLITS
    ):
        raise ValueError("Incomplete split or training genre after audio extraction.")
    x = lambda df, split: df.loc[df.split == split, FEATURES].to_numpy(dtype=np.float32)
    y = lambda split: deam.loc[deam.split == split, TARGETS].to_numpy(dtype=np.float32)
    xs = StandardScaler().fit(np.concatenate([x(deam, "training"), x(fma, "training")]))
    ys = StandardScaler().fit(y("training"))
    gmap = {g: i for i, g in enumerate(genres)}

    def tensors(df, split):
        values = torch.from_numpy(xs.transform(x(df, split)).astype(np.float32))
        targets = (
            torch.from_numpy(ys.transform(y(split)).astype(np.float32))
            if df is deam
            else torch.tensor(
                df.loc[df.split == split, "genre"].map(gmap).to_numpy(),
                dtype=torch.long,
            )
        )
        return values, targets

    dl, fl = [
        DataLoader(
            TensorDataset(*tensors(df, "training")),
            batch_size=args.batch_size,
            shuffle=True,
        )
        for df in (deam, fma)
    ]
    dv, fv = [
        tuple(t.to(device()) for t in tensors(df, "validation")) for df in (deam, fma)
    ]
    model = JointMusicMLP(len(FEATURES), genres).to(device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    best, state, stale, history = float("inf"), None, 0, []
    steps = max(len(dl), len(fl))
    for epoch in range(1, args.epochs + 1):
        model.train()
        di, fi, total = batches_forever(dl), batches_forever(fl), 0.0
        for _ in range(steps):
            dx, dy = (t.to(device()) for t in next(di))
            fx, fy = (t.to(device()) for t in next(fi))
            loss = mse(model(dx)[0], dy) + args.genre_weight * ce(model(fx)[1], fy)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            dloss, floss = (
                mse(model(dv[0])[0], dv[1]).item(),
                ce(model(fv[0])[1], fv[1]).item(),
            )
        val = dloss + args.genre_weight * floss
        history.append(
            dict(
                epoch=epoch,
                train_joint_loss=total / steps,
                deam_val_mse_scaled=dloss,
                fma_val_cross_entropy=floss,
                validation_joint_loss=val,
            )
        )
        print(f"Epoch {epoch}: train={total/steps:.4f}, val={val:.4f}", flush=True)
        if val < best:
            best, state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if state is None:
        raise RuntimeError("No valid model checkpoint.")
    model.load_state_dict(state)
    torch.save(
        model.cpu().checkpoint(FEATURES, genres, args.seconds),
        out / "music_emotion_mlp.pt",
    )
    joblib.dump(dict(x_scaler=xs, y_scaler=ys), out / "music_scalers.joblib")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    print(json.dumps(music_evaluation(out, save=True, smoke=args.quick), indent=2))


def train_scene(args, out):
    if (out / "scene.pt").exists():
        raise FileExistsError(f"Already trained: {out}. Use --output for a new run.")
    out.mkdir(parents=True, exist_ok=True)
    _, x, y = scene_split("train", 128 if args.quick else 0)
    _, xv, yv = scene_split("val", 64 if args.quick else 0)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-5] = 1
    normalized = np.clip((x - mean) / std, -10, 10).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(normalized), torch.from_numpy(y)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = SceneMLP().to(device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            loss = (
                -(yb.to(device()) * model(xb.to(device())).log_softmax(1)).sum(1).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        model.eval()
        val = scene_metrics(yv, scene_probabilities(model, xv, mean, std))[
            "js_divergence"
        ]
        history.append(
            dict(epoch=epoch, train_cross_entropy=total / len(x), val_js_divergence=val)
        )
        print(f"Epoch {epoch}: train={total/len(x):.4f}, val={val:.4f}")
        if val < best:
            best, state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    if state is None:
        raise RuntimeError("No valid scene checkpoint.")
    model.load_state_dict(state)
    model.eval()
    ids, xt, yt = scene_split("test", 64 if args.quick else 0)
    pred = scene_probabilities(model, xt, mean, std)
    torch.save(
        dict(
            model_state_dict=model.cpu().state_dict(),
            input_mean=torch.from_numpy(mean),
            input_std=torch.from_numpy(std),
            label_names=EMOTIONS,
            input_mode="mean_std",
        ),
        out / "scene.pt",
    )
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    pd.DataFrame(
        {
            "video_id": ids,
            **{f"true_{e}": yt[:, i] for i, e in enumerate(EMOTIONS)},
            **{f"pred_{e}": pred[:, i] for i, e in enumerate(EMOTIONS)},
        }
    ).to_csv(out / "test_predictions.csv", index=False)
    baseline = y.mean(0)
    metrics = {
        "validation": {
            "mlp": scene_metrics(yv, scene_probabilities(model, xv, mean, std)),
            "mean_baseline": scene_metrics(yv, np.tile(baseline, (len(yv), 1))),
        },
        "test": {
            "mlp": scene_metrics(yt, pred),
            "mean_baseline": scene_metrics(yt, np.tile(baseline, (len(yt), 1))),
        },
        "splits": {"train": len(x), "val": len(xv), "test": len(xt)},
        "smoke_subset": args.quick,
    }
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", action="store_true", help="Train the scene model instead")
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Check music labels and splits without training",
    )
    p.add_argument(
        "--quick", action="store_true", help="Small development run, not final results"
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--genre-weight", type=float, default=1)
    p.add_argument("--strict-deam-artist", action="store_true")
    args = p.parse_args()
    args.epochs = (
        args.epochs
        if args.epochs is not None
        else (1 if args.quick else 60 if args.scene else 80)
    )
    if (
        min(args.epochs, args.batch_size, args.patience, args.genre_weight) <= 0
        or args.seconds < 2
        or (args.scene and args.audit_only)
    ):
        p.error("Invalid training options.")
    seed_everything()
    out = (
        args.output
        or (
            RESULTS / ("scene_quick" if args.scene else "music_quick")
            if args.quick
            else SCENE if args.scene else MUSIC
        )
    ).resolve()
    (train_scene if args.scene else train_music)(args, out)


if __name__ == "__main__":
    main()
