import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import ROOT, DATA, MODELS, MUSIC, CATALOG, SCENE_MODEL, EMOTIONS
from .models import MusicPredictor, load_scene, scene_probabilities, device
from .preprocess import (
    load_music,
    local_path,
    resolve_audio,
    extract_features,
    scene_split,
    visual_summary,
)

REACTION_VA = np.asarray(
    [
        (0.80, 0.65),
        (0.80, 0.95),
        (0.95, 0.70),
        (0.65, 0.30),
        (0.70, 0.50),
        (0.65, 0.20),
        (0.55, 0.35),
        (-0.85, 0.85),
        (-0.60, 0.75),
        (-0.55, 0.65),
        (-0.65, 0.30),
        (-0.80, 0.20),
        (-0.95, 0.60),
        (-0.80, 0.70),
        (-0.80, 0.90),
        (-0.55, 0.60),
        (-0.55, 0.45),
        (0.10, 0.50),
        (0.00, 0.85),
        (0.15, 0.50),
        (-0.25, 0.60),
    ],
    dtype=np.float32,
)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_identity(run, allow_smoke=False):
    report = json.loads((run / "metrics.json").read_text())
    if report["smoke_subset"] and not allow_smoke:
        raise ValueError("Test model only. Use a full model or --allow-smoke-model.")
    return {
        "checkpoint_sha256": file_hash(run / "music_emotion_mlp.pt"),
        "scalers_sha256": file_hash(run / "music_scalers.joblib"),
        "smoke_subset": report["smoke_subset"],
    }


def write_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)


def build_catalog(run=MUSIC, output=CATALOG, allow_smoke=False):
    identity = model_identity(run, allow_smoke)
    predictor = MusicPredictor(run)
    rows = []
    for frame in load_music(run, predictor.seconds):
        if frame.sample_id.duplicated().any() or any(
            f"{r.dataset}:{r.song_id}" != r.sample_id for r in frame.itertuples()
        ):
            raise ValueError("Invalid music sample IDs.")
        va, genre = predictor.predict(
            frame[predictor.columns].to_numpy(dtype=np.float32)
        )
        if not np.isfinite(va).all():
            raise ValueError("Invalid music predictions.")
        va = va.clip(1, 9)
        rows.append(
            pd.DataFrame(
                dict(
                    song_id=frame.sample_id,
                    dataset=frame.dataset,
                    audio_path=[
                        local_path(resolve_audio(r)) for r in frame.itertuples()
                    ],
                    source_split=frame.split,
                    pred_valence=va[:, 0],
                    pred_arousal=va[:, 1],
                    pred_genre=[predictor.genres[i] for i in genre],
                )
            )
        )
    frame = pd.concat(rows, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "music_predictions_all.csv"
    write_csv(frame, csv_path)
    (output / "music_catalog.json").write_text(
        json.dumps(
            {
                **identity,
                "feature_seconds": predictor.seconds,
                "catalog_sha256": file_hash(csv_path),
                "counts": frame.dataset.value_counts().to_dict(),
            },
            indent=2,
        )
    )
    print(f"Catalog ready: {len(frame):,} tracks in {output}")
    return frame


def load_catalog(run=MUSIC, output=CATALOG, allow_smoke=False):
    identity = model_identity(run, allow_smoke)
    csv_path = output / "music_predictions_all.csv"
    meta = json.loads((output / "music_catalog.json").read_text())
    if any(meta.get(k) != v for k, v in identity.items()) or meta[
        "catalog_sha256"
    ] != file_hash(csv_path):
        raise ValueError("Catalog and checkpoint differ. Run python -m src.inference.")
    frame = pd.read_csv(csv_path, dtype={"song_id": str})
    if (
        frame.song_id.duplicated().any()
        or frame.dataset.value_counts().to_dict() != meta["counts"]
        or set(frame.dataset) != {"deam", "fma"}
    ):
        raise ValueError("Invalid music catalog.")
    if not all((ROOT / p).is_file() for p in frame.audio_path):
        raise FileNotFoundError(
            "Missing catalog audio. Check data and rebuild the catalog."
        )
    return frame, meta


def scene_va(prob):
    raw = np.asarray(prob) @ REACTION_VA
    return np.asarray([5 + 4 * raw[0], 1 + 8 * raw[1]])


def recommend(frame, probabilities, strategy="Match", top_k=5):
    scene = scene_va(probabilities)
    target = scene.copy()
    if strategy.lower() == "contrast":
        target[0] = 10 - target[0]
    distances = np.linalg.norm(
        (frame[["pred_valence", "pred_arousal"]].to_numpy() - target) / 8, axis=1
    )
    n = min(top_k, len(frame))
    best = np.argpartition(distances, n - 1)[:n]
    best = best[np.argsort(distances[best])]
    rows = frame.iloc[best].copy()
    rows["distance"] = distances[best]
    rows["rank"] = np.arange(1, n + 1)
    return scene, rows


class MusicLibrary:
    def __init__(self, run=MUSIC, output=CATALOG, allow_smoke=False):
        self.frame, meta = load_catalog(run, output, allow_smoke)
        self.run, self.predictor = run, None
        self.extra = (
            output
            / f"uploads_{meta['checkpoint_sha256'][:16]}_{meta['scalers_sha256'][:16]}.csv"
        )
        if self.extra.exists():
            extra = pd.read_csv(self.extra, dtype={"song_id": str})
            extra = extra[extra.audio_path.map(lambda p: (ROOT / p).is_file())]
            self.frame = pd.concat(
                [self.frame, extra], ignore_index=True
            ).drop_duplicates("song_id", keep="last")

    def track(self, song_id):
        row = self.frame[self.frame.song_id == song_id]
        if row.empty:
            raise ValueError("Track not found.")
        return str(ROOT / row.iloc[0].audio_path)

    def add(self, audio):
        if not audio or Path(audio).suffix.lower() not in {
            ".mp3",
            ".wav",
            ".flac",
            ".ogg",
            ".m4a",
        }:
            raise ValueError("Upload an audio file first.")
        path = Path(audio)
        if self.predictor is None:
            self.predictor = MusicPredictor(self.run)
        p = self.predictor
        desc = extract_features(path, p.seconds)
        va, genre = p.predict(
            np.asarray([[desc[c] for c in p.columns]], dtype=np.float32)
        )
        if not np.isfinite(va).all():
            raise ValueError("Invalid audio prediction.")
        val, ar = va[0].clip(1, 9)
        sid = "custom_" + file_hash(path)[:12]
        dest = DATA / "music_extra" / (sid + path.suffix.lower())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)
        row = pd.DataFrame(
            [
                dict(
                    song_id=sid,
                    dataset="custom",
                    audio_path=local_path(dest),
                    source_split="upload",
                    pred_valence=val,
                    pred_arousal=ar,
                    pred_genre=p.genres[genre[0]],
                )
            ]
        )
        self.frame = pd.concat([self.frame, row], ignore_index=True).drop_duplicates(
            "song_id", keep="last"
        )
        write_csv(self.frame[self.frame.dataset == "custom"], self.extra)
        return f"Added {sid} · {p.genres[genre[0]]} · {len(self.frame):,} tracks"


def video_frames(path, limit=120):
    import cv2
    from PIL import Image
    from scenedetect import detect, AdaptiveDetector

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot open video. Try an MP4.")
    fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = count / fps if fps > 0 else 0
    try:
        if not 0.2 < duration <= limit:
            raise ValueError(f"Video duration must be between 0.2 and {limit}s.")
        try:
            scenes = detect(
                str(path), AdaptiveDetector(adaptive_threshold=3), show_progress=False
            )
            mids = [(a.get_seconds() + b.get_seconds()) / 2 for a, b in scenes]
        except Exception:
            mids = []
        fallback = len(mids) < 8
        if fallback:
            mids = np.linspace(0.03 * duration, 0.97 * duration, 8)
        if len(mids) > 64:
            mids = np.asarray(mids)[
                np.linspace(0, len(mids) - 1, 64).round().astype(int)
            ]
        frames = []
        for t in mids:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            ok, frame = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if not frames:
            raise ValueError("No usable video frames.")
        return frames, duration, fallback
    finally:
        cap.release()


class ScenePredictor:
    def __init__(self, path=SCENE_MODEL):
        self.device = device()
        self.model, self.mean, self.std = load_scene(path, self.device)
        self.vit = None

    @torch.inference_mode()
    def predict_video(self, path):
        from transformers import ViTModel, ViTImageProcessor

        frames, duration, fallback = video_frames(path)
        if self.vit is None:
            folder = MODELS / "vit_encoder"
            source = (
                str(folder)
                if (folder / "config.json").exists()
                else "google/vit-base-patch16-224"
            )
            self.processor = ViTImageProcessor.from_pretrained(source)
            self.vit = ViTModel.from_pretrained(source).to(self.device).eval()
        z = []
        for i in range(0, len(frames), 8):
            inputs = self.processor(images=frames[i : i + 8], return_tensors="pt")
            pooled = self.vit(
                **{k: v.to(self.device) for k, v in inputs.items()}
            ).pooler_output
            if pooled is None:
                raise RuntimeError("ViT has no pooler output.")
            z.append(pooled.cpu())
        x = visual_summary(torch.cat(z))[None, :]
        return (
            scene_probabilities(self.model, x, self.mean, self.std)[0],
            duration,
            fallback,
        )


def mux(video, audio, duration, output=None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is not installed or is not on PATH.")
    if output is None:
        name = hashlib.sha256((str(video) + str(audio)).encode()).hexdigest()[:12]
        output = ROOT / "examples" / "outputs" / f"scene2score_{name}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-stream_loop",
        "-1",
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-af",
        f"afade=t=in:st=0:d=0.7,afade=t=out:st={max(0,duration-1.5):.3f}:d=1.2",
        "-t",
        f"{duration:.3f}",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    return str(output)


def offline_recommendations(frame, scene_path, output):
    model, mean, std = load_scene(scene_path)
    rows = []
    for split in ("train", "val", "test"):
        ids, x, _ = scene_split(split)
        probs = scene_probabilities(model, x, mean, std)
        for vid, prob in zip(ids, probs):
            for strategy in ("Match", "Contrast"):
                _, ranked = recommend(frame, prob, strategy)
                rows.extend(
                    dict(video_id=vid, split=split, strategy=strategy, **r)
                    for r in ranked.to_dict("records")
                )
    write_csv(pd.DataFrame(rows), output / "recommendations.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MUSIC)
    p.add_argument("--output", type=Path, default=CATALOG)
    p.add_argument("--scene-model", type=Path, default=SCENE_MODEL)
    p.add_argument("--allow-smoke-model", action="store_true")
    p.add_argument(
        "--song", type=Path, help="Predict one track instead of building the catalog"
    )
    p.add_argument(
        "--video",
        type=Path,
        help="Recommend tracks for one video using the existing catalog",
    )
    p.add_argument(
        "--all-scenes", action="store_true", help="Also rank all Video2Reaction scenes"
    )
    args = p.parse_args()
    if args.song:
        model_identity(args.model, args.allow_smoke_model)
        model = MusicPredictor(args.model)
        desc = extract_features(args.song, model.seconds)
        va, genre = model.predict(
            np.array([[desc[c] for c in model.columns]], dtype=np.float32)
        )
        print(
            f"Valence: {va[0,0]:.2f} | Arousal: {va[0,1]:.2f} | Genre: {model.genres[genre[0]]}"
        )
    elif args.video:
        frame, _ = load_catalog(args.model, args.output, args.allow_smoke_model)
        prob, _, _ = ScenePredictor(args.scene_model).predict_video(args.video)
        _, ranked = recommend(frame, prob)
        print(
            ranked[["rank", "song_id", "pred_genre", "distance"]].to_string(index=False)
        )
    else:
        frame = build_catalog(args.model, args.output, args.allow_smoke_model)
        if args.all_scenes:
            offline_recommendations(frame, args.scene_model, args.output)


if __name__ == "__main__":
    main()
