import random
import numpy as np
import torch
from torch import nn
import joblib

from . import EMOTIONS, SEED


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EmotionMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class JointMusicMLP(nn.Module):
    def __init__(self, input_dim, genres):
        super().__init__()
        self.emotion = EmotionMLP(input_dim)
        self.genre = nn.Linear(64, len(genres))

    def forward(self, x):
        h = self.emotion.net[:-1](x)
        return self.emotion.net[-1](h), self.genre(h)

    def checkpoint(self, columns, genres, seconds):
        # Keep the existing checkpoint format, including the shared emotion head.
        return {
            "state_dict": self.emotion.state_dict(),
            "genre_state_dict": self.genre.state_dict(),
            "feature_columns": columns,
            "target_columns": ["valence_mean", "arousal_mean"],
            "genre_names": genres,
            "feature_seconds": seconds,
        }


class SceneMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, len(EMOTIONS)),
        )

    def forward(self, x):
        return self.net(x)


class MusicPredictor:
    def __init__(self, folder, target_device=None):
        self.device = target_device or device()
        ckpt = torch.load(
            folder / "music_emotion_mlp.pt", map_location="cpu", weights_only=True
        )
        self.columns, self.genres, self.seconds = (
            ckpt["feature_columns"],
            ckpt["genre_names"],
            ckpt["feature_seconds"],
        )
        self.model = (
            JointMusicMLP(len(self.columns), self.genres).to(self.device).eval()
        )
        self.model.emotion.load_state_dict(ckpt["state_dict"])
        self.model.genre.load_state_dict(ckpt["genre_state_dict"])
        self.scalers = joblib.load(
            folder / "music_scalers.joblib"
        )  # Only load trusted project artifacts.

    @torch.inference_mode()
    def predict(self, matrix, batch_size=256):
        x = self.scalers["x_scaler"].transform(matrix).astype(np.float32)
        scores, genres = [], []
        for start in range(0, len(x), batch_size):
            va, logits = self.model(
                torch.from_numpy(x[start : start + batch_size]).to(self.device)
            )
            scores.append(va.cpu().numpy())
            genres.extend(logits.argmax(1).cpu().tolist())
        va = self.scalers["y_scaler"].inverse_transform(np.concatenate(scores))
        return va, np.asarray(genres)


def load_scene(path, target_device=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if list(ckpt["label_names"]) != EMOTIONS:
        raise ValueError("Scene label order differs from the model.")
    model = SceneMLP().to(target_device or device()).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    return (
        model,
        np.asarray(ckpt["input_mean"], dtype=np.float32),
        np.asarray(ckpt["input_std"], dtype=np.float32),
    )


@torch.inference_mode()
def scene_probabilities(model, x, mean, std, batch_size=256):
    x = np.clip((x - mean) / std, -10, 10).astype(np.float32)
    target_device = next(model.parameters()).device
    return np.concatenate(
        [
            model(torch.from_numpy(x[i : i + batch_size]).to(target_device))
            .softmax(1)
            .cpu()
            .numpy()
            for i in range(0, len(x), batch_size)
        ]
    )
