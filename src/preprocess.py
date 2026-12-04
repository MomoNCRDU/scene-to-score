import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import (
    ROOT,
    DATA,
    MUSIC,
    DEAM_AUDIO,
    DEAM_CACHE,
    DEAM_REFERENCE,
    FMA_AUDIO,
    FMA_TRACKS,
    EMOTIONS,
    FEATURES,
    SEED,
    SPLITS,
    TARGETS,
)


def local_path(path):
    return str(Path(path).resolve().relative_to(ROOT))


def fma_path(sid):
    name = f"{int(sid):06d}"
    return FMA_AUDIO / name[:3] / f"{name}.mp3"


def deam_paths():
    paths = {}
    for p in sorted(DEAM_AUDIO.rglob("*")):
        if (
            p.is_file()
            and p.stem.isdecimal()
            and p.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg"}
        ):
            paths.setdefault(int(p.stem), p)
    return paths


def resolve_audio(row, deam=None):
    path = ROOT / str(row.audio_path)
    if not path.is_file():
        path = (
            fma_path(row.song_id)
            if row.dataset == "fma"
            else (deam or deam_paths()).get(int(row.song_id))
        )
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Audio missing: {row.sample_id}")
    return path.resolve()


def canonical(value):
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(value)).casefold() if c.isalnum()
    )


def deam_identities():
    fields = [
        (2013, "song_id", "Artist", "Song title"),
        (2014, "Id", "Artist", "Track"),
        (2015, "id", "artist", "title"),
    ]
    identities = {}
    for year, sid, artist, title in fields:
        with (DEAM_AUDIO / "metadata" / f"metadata_{year}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for row in csv.DictReader(f):
                if not str(row.get(sid, "")).strip().isdigit():
                    continue
                key = int(row[sid])
                if key in identities:
                    raise ValueError(f"Duplicate DEAM metadata ID: {key}")
                identities[key] = (
                    canonical(row[artist] or ""),
                    canonical(row[title] or ""),
                )
    return identities


def deam_manifest(identities):
    path = next(
        iter(sorted(DEAM_AUDIO.rglob("static_annotations_averaged_songs_1_2000.csv"))),
        None,
    )
    if path is None:
        raise FileNotFoundError("Extract DEAM annotation files into data/music.")
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    frame = (
        frame[["song_id", *TARGETS]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .drop_duplicates("song_id")
    )
    frame["song_id"] = frame.song_id.astype(int)
    paths = deam_paths()
    frame = (
        frame[frame.song_id.isin(paths)]
        .sort_values("song_id")
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    frame["audio_path"] = [local_path(paths[i]) for i in frame.song_id]
    tr, other = train_test_split(
        np.arange(len(frame)), test_size=0.30, random_state=SEED
    )
    va, te = train_test_split(other, test_size=0.50, random_state=SEED)
    if set(frame.iloc[te].song_id) != set(pd.read_csv(DEAM_REFERENCE).song_id):
        raise ValueError("DEAM split differs from the original test reference.")
    for split, indices in zip(SPLITS, (tr, va, te)):
        frame.loc[indices, "split"] = split
    if any(i not in identities or not all(identities[i]) for i in frame.song_id):
        raise ValueError("Missing DEAM artist/title metadata.")
    frame[["artist_key", "title_key"]] = [identities[i] for i in frame.song_id]
    frame["dataset"] = "deam"
    frame["sample_id"] = "deam:" + frame.song_id.astype(str)
    return frame


def remove_overlap(frame, columns):
    seen, keep = set(), []
    for split in reversed(SPLITS):
        group = frame[frame.split == split]
        keys = list(group[columns].itertuples(index=False, name=None))
        keep.extend(i for i, key in zip(group.index, keys) if key not in seen)
        seen.update(keys)
    return frame.loc[sorted(keep)].reset_index(drop=True), len(frame) - len(keep)


def overlaps(frame, column):
    groups = [set(frame.loc[frame.split == s, column]) for s in SPLITS]
    return {
        f"{SPLITS[i]}_{SPLITS[j]}": len(groups[i] & groups[j])
        for i in range(3)
        for j in range(i + 1, 3)
    }


def fma_manifest(identities):
    artists = {a for a, _ in identities.values() if a}
    titles = {t for _, t in identities.values() if t}
    official, excluded, rows, seen = Counter(), Counter(), [], set()
    with FMA_TRACKS.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        cols = {key: i for i, key in enumerate(zip(next(reader), next(reader)))}
        for row in reader:
            if not row or not row[0].isdigit():
                continue
            get = lambda group, name: row[cols[group, name]].strip()
            if get("set", "subset") not in {"small", "medium"}:
                continue
            sid, split = int(row[0]), get("set", "split")
            if sid in seen or split not in SPLITS:
                raise ValueError(f"Invalid FMA track or split: {sid}, {split}")
            seen.add(sid)
            official[split] += 1
            genre, aid = get("track", "genre_top"), get("artist", "id")
            artist, title = canonical(get("artist", "name")), canonical(
                get("track", "title")
            )
            path = fma_path(sid)
            reason = next(
                (
                    why
                    for flag, why in [
                        (not path.is_file(), "missing_audio"),
                        (not genre, "missing_genre"),
                        (not (artist and title and aid), "missing_identity"),
                        (artist in artists, "artist_matches_deam"),
                        (title in titles, "title_matches_deam"),
                    ]
                    if flag
                ),
                None,
            )
            if reason:
                excluded[reason] += 1
                continue
            rows.append(
                dict(
                    dataset="fma",
                    song_id=sid,
                    sample_id=f"fma:{sid}",
                    split=split,
                    genre=genre,
                    artist_id=aid,
                    artist_key=artist,
                    title_key=title,
                    audio_path=local_path(path),
                )
            )
    if len(seen) != 25000:
        raise ValueError(f"Expected 25,000 official Medium tracks, found {len(seen)}.")
    frame, excluded["cross_split_recording"] = remove_overlap(
        pd.DataFrame(rows), ["artist_key", "title_key"]
    )
    if any(overlaps(frame, "artist_id").values()):
        raise ValueError("FMA artist IDs cross official splits.")
    frame, excluded["cross_split_artist_name"] = remove_overlap(frame, ["artist_key"])
    return frame, {"official_fma": dict(official), "excluded_fma": dict(excluded)}


def music_manifests(strict_artist=False):
    identities = deam_identities()
    deam, duplicates = remove_overlap(
        deam_manifest(identities), ["artist_key", "title_key"]
    )
    extra = 0
    if strict_artist:
        deam, extra = remove_overlap(deam, ["artist_key"])
    fma, audit = fma_manifest(identities)
    genres = sorted(fma.loc[fma.split == "training", "genre"].unique())
    combined = pd.concat([deam, fma], ignore_index=True)
    if (
        combined.sample_id.duplicated().any()
        or set(fma.genre) != set(genres)
        or any(overlaps(fma, "artist_key").values())
    ):
        raise ValueError("Invalid joint split or genre mapping.")
    counts = {
        name: {s: int((df.split == s).sum()) for s in SPLITS}
        for name, df in (("deam", deam), ("fma", fma))
    }
    if not all(n for group in counts.values() for n in group.values()):
        raise ValueError("An audio split is empty.")
    audit.update(
        counts=counts,
        genre_to_id={g: i for i, g in enumerate(genres)},
        excluded_deam_cross_split_recordings=duplicates,
        excluded_deam_cross_split_artist_name=extra,
        deam_artist_overlap_counts=overlaps(deam, "artist_key"),
        fma_genre_counts=pd.crosstab(fma.genre, fma.split).to_dict(orient="index"),
        deam_test_verified_against_saved_report=True,
    )
    return deam, fma, genres, audit


def quick_subset(frame, by_genre=False):
    keys = ["split", "genre"] if by_genre else "split"
    return pd.concat(
        [
            g.sample(n=min(len(g), 1 if by_genre else 12), random_state=SEED)
            for _, g in frame.groupby(keys, sort=True)
        ],
        ignore_index=True,
    )


def extract_features(path, seconds=30):
    y, sr = librosa.load(str(path), sr=22050, mono=True, duration=seconds)
    if len(y) < 2 * sr:
        raise ValueError("Audio shorter than 2 seconds.")
    kw = dict(y=y, sr=sr, hop_length=512)
    onset = librosa.onset.onset_strength(**kw)
    arrays = {
        **{
            f"mfcc_{i+1}": a
            for i, a in enumerate(librosa.feature.mfcc(**kw, n_mfcc=13))
        },
        **{f"chroma_{i+1}": a for i, a in enumerate(librosa.feature.chroma_stft(**kw))},
        "centroid": librosa.feature.spectral_centroid(**kw),
        "bandwidth": librosa.feature.spectral_bandwidth(**kw),
        "rolloff": librosa.feature.spectral_rolloff(**kw),
        "rms": librosa.feature.rms(y=y, hop_length=512),
        "zcr": librosa.feature.zero_crossing_rate(y=y, hop_length=512),
        "onset_strength": onset,
    }
    result = {
        f"f_{name}_{stat}": float(fn(a))
        for name, a in arrays.items()
        for stat, fn in (("mean", np.mean), ("std", np.std))
    }
    result["f_tempo"] = float(
        np.asarray(
            librosa.feature.tempo(onset_envelope=onset, sr=sr, hop_length=512)
        ).ravel()[0]
    )
    return result


def cache_records(paths, ids, seconds):
    records, wanted = {}, set(ids)
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        frame = pd.read_csv(path, usecols=["song_id", "feature_seconds", *FEATURES])
        frame = frame[
            frame.song_id.isin(wanted) & np.isclose(frame.feature_seconds, seconds)
        ]
        for row in frame.to_dict("records"):
            if np.isfinite([row[c] for c in FEATURES]).all():
                records[int(row["song_id"])] = row
    return records


def features_for(frame, run, seconds, extract=False):
    source = frame.dataset.iloc[0]
    cache = run / f"{source}_features.csv"
    paths = [DEAM_CACHE, cache] if source == "deam" else [cache]
    if extract and source == "fma":
        paths.insert(0, MUSIC / "fma_features.csv")
    records = cache_records(paths, frame.song_id, seconds)
    missing = frame[~frame.song_id.isin(records)]
    failures = []
    if len(missing) and not extract:
        raise ValueError(
            f"Missing {len(missing)} cached {source} feature rows in {run}."
        )
    if extract:
        print(f"{source}: {len(records)} cached, {len(missing)} to extract", flush=True)

        def save():
            temp = cache.with_suffix(".tmp")
            pd.DataFrame(list(records.values())).to_csv(temp, index=False)
            temp.replace(cache)

        for i, row in enumerate(missing.itertuples(index=False), 1):
            try:
                desc = extract_features(ROOT / row.audio_path, seconds)
                if (
                    set(desc) != set(FEATURES)
                    or not np.isfinite(list(desc.values())).all()
                ):
                    raise ValueError("Invalid audio features.")
                records[row.song_id] = {
                    "song_id": row.song_id,
                    "feature_seconds": seconds,
                    **desc,
                }
            except Exception as exc:
                failures.append(
                    dict(sample_id=row.sample_id, split=row.split, error=str(exc))
                )
            if i % 200 == 0 and records:
                save()
                print(f"Extracted {i}/{len(missing)}", flush=True)
        if records:
            save()
    if not records:
        raise ValueError(f"No usable {source} features.")
    return (
        frame.merge(
            pd.DataFrame(list(records.values())).drop(columns="feature_seconds"),
            on="song_id",
            validate="one_to_one",
        ),
        failures,
    )


def load_music(run, seconds):
    manifest = pd.read_csv(run / "usable_manifest.csv")
    deam = features_for(manifest[manifest.dataset == "deam"], run, seconds)[0]
    fma = features_for(manifest[manifest.dataset == "fma"], run, seconds)[0]
    return deam, fma


def visual_summary(tensor):
    z = torch.as_tensor(tensor, dtype=torch.float32)
    if (
        z.ndim != 2
        or z.shape[0] == 0
        or z.shape[1] != 768
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Invalid visual features.")
    return torch.cat((z.mean(0), z.std(0, unbiased=False))).numpy()


def scene_split(split, limit=0):
    folder = DATA / "video2reaction"
    metadata = json.loads((folder / f"{split}.json").read_text(encoding="utf-8"))
    path = folder / f"{split}_vit_bert-base-uncased_clap_general_hubert_large.pt"
    features = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    ids = [i for i in metadata if i in features]
    ids = ids[:limit] if limit else ids
    valid, x, y = [], [], []
    for sid in ids:
        try:
            dist = metadata[sid]["reaction_outcome"]["reaction_distribution"]
            label = np.asarray(
                [float(dist.get(e, 0)) for e in EMOTIONS], dtype=np.float32
            )
            if (
                set(dist) - set(EMOTIONS)
                or (label < 0).any()
                or not np.isfinite(label).all()
                or not label.sum()
            ):
                raise ValueError("Invalid reaction label.")
            z = visual_summary(features[sid]["visual_feature"])
        except (ValueError, TypeError, KeyError):
            continue
        valid.append(sid)
        x.append(z)
        y.append(label / label.sum())
    if not valid:
        raise ValueError(f"No valid scenes in {split}.")
    print(f"{split}: {len(valid)} scenes, {len(ids)-len(valid)} skipped", flush=True)
    return valid, np.stack(x), np.stack(y)
