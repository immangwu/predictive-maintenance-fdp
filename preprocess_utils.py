"""Shared preprocessing functions used across all pipeline pages."""
import numpy as np
import librosa

SR      = 16_000
N_FFT   = 1024
HOP     = 256
N_MELS  = 64
PATCH   = 64
OVERLAP = 50


def load_audio(path, sr=SR):
    y, sr_out = librosa.load(path, sr=sr, mono=True)
    return y, sr_out


def mel_db(y, sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    return librosa.power_to_db(S, ref=np.max)


def normalize(S, method="minmax"):
    if method == "minmax":
        lo, hi = S.min(), S.max()
        return (S - lo) / (hi - lo + 1e-8)
    return (S - S.mean()) / (S.std() + 1e-8)


def extract_patches(S_norm, patch_size=PATCH, overlap=OVERLAP):
    n_mel, n_t = S_norm.shape
    h = min(patch_size, n_mel)
    step = max(1, int(patch_size * (1 - overlap / 100)))
    patches = [S_norm[:h, t : t + patch_size]
               for t in range(0, n_t - patch_size + 1, step)]
    if not patches:
        return np.empty((0, h, patch_size), dtype=np.float32)
    return np.array(patches, dtype=np.float32)


def process_file(path, sr=SR, n_fft=N_FFT, hop=HOP, n_mels=N_MELS,
                 patch_size=PATCH, overlap=OVERLAP, norm="minmax"):
    y, sr_out = load_audio(path, sr)
    S_db   = mel_db(y, sr_out, n_fft, hop, n_mels)
    S_norm = normalize(S_db, norm)
    patches = extract_patches(S_norm, patch_size, overlap)
    return patches, S_db, S_norm, y, sr_out


def flatten(X):
    """(n, h, w) → (n, h*w) for sklearn models."""
    return X.reshape(len(X), -1).astype(np.float32)
