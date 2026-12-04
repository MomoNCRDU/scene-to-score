"""Shared project paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MUSIC = RESULTS / "music"
CATALOG = RESULTS / "catalog"
SCENE = RESULTS / "scene"
SCENE_MODEL = SCENE / "scene.pt"
FMA_AUDIO = DATA / "fma_medium"
FMA_TRACKS = DATA / "fma_metadata" / "tracks.csv"
DEAM_AUDIO = DATA / "music"
DEAM_CACHE = DATA / "processed" / "deam_audio_features.csv"
DEAM_REFERENCE = RESULTS / "deam_reference.csv"
SEED = 42
SPLITS = ("training", "validation", "test")
TARGETS = ["valence_mean", "arousal_mean"]
EMOTIONS = ["amusement", "excitement", "joy", "caring", "admiration", "relief", "approval",
            "fear", "nervousness", "embarrassment", "disappointment", "sadness", "grief",
            "disgust", "anger", "annoyance", "disapproval", "realization", "surprise", "curiosity", "confusion"]
FEATURES = sorted([f"f_{name}_{stat}" for name in [
    *[f"mfcc_{i}" for i in range(1, 14)], *[f"chroma_{i}" for i in range(1, 13)],
    "centroid", "bandwidth", "rolloff", "rms", "zcr", "onset_strength",
] for stat in ("mean", "std")] + ["f_tempo"])
