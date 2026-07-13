"""
models.py
---------
Deep learning algorithms and data processing functions for EEG emotion prediction.
Contains CNN model builders and signal processing utilities.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Conv2D, Conv1D, MaxPooling2D, MaxPooling1D, Flatten,
    GlobalAveragePooling1D, GlobalAveragePooling2D, Dropout, BatchNormalization,
    Input, Reshape
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from typing import Tuple, Dict, Any, Optional, List
from matplotlib import mlab


def build_1d_cnn(input_shape: Tuple[int, int], n_classes: int, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Build a Conv1D-based model for raw multi-channel time-series input."""
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(2),
        Dropout(0.2),
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(2),
        Dropout(0.3),
        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def build_simple_2d_cnn(input_shape: Tuple[int, int, int], n_classes: int, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Build a simple 2D CNN for spectrogram images."""
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def band_power_from_fft(sig: np.ndarray, fs: int = 250) -> Dict[str, float]:
    """Compute average band power across channels using the FFT-based PSD."""
    if sig.ndim == 1:
        sig = sig[:, None]
    n = sig.shape[0]
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig, axis=0)) ** 2) / n
    bands = {
        'Delta (0.5-4Hz)': (0.5, 4),
        'Theta (4-8Hz)': (4, 8),
        'Alpha (8-13Hz)': (8, 13),
        'Beta (13-30Hz)': (13, 30),
        'Gamma (30-100Hz)': (30, 100)
    }
    band_powers = {}
    total = 0.0
    for name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        power = psd[idx, :].mean()
        band_powers[name] = float(power)
        total += power
    if total > 0:
        for k in band_powers:
            band_powers[k] = band_powers[k] / total
    return band_powers


def compute_spectrogram(sig: np.ndarray, fs: int = 250, nperseg: int = 256, noverlap: int = 128):
    """Compute spectrogram for a single channel or average across channels."""
    if sig.ndim == 2 and sig.shape[1] > 1:
        S_list = []
        for ch in range(sig.shape[1]):
            S, freqs, t = mlab.specgram(sig[:, ch], NFFT=nperseg, Fs=fs, noverlap=noverlap)
            S_list.append(S)
        Sxx = np.mean(np.stack(S_list, axis=0), axis=0)
        return freqs, t, Sxx
    else:
        chsig = sig.flatten()
        Sxx, freqs, t = mlab.specgram(chsig, NFFT=nperseg, Fs=fs, noverlap=noverlap)
        return freqs, t, Sxx


def spectrogram_image(sig_1d: np.ndarray, size: int = 64, fs: int = 250) -> np.ndarray:
    """Turn a single 1D time-series into a fixed-size (size, size) log-magnitude
    spectrogram image, robust to very short signals (small nperseg/noverlap)."""
    from scipy.ndimage import zoom

    T = len(sig_1d)
    nperseg = min(size, max(4, T))
    if nperseg > T:
        nperseg = T
    noverlap = max(0, nperseg // 2)
    if noverlap >= nperseg:
        noverlap = nperseg - 1

    try:
        freqs, t, Sxx = compute_spectrogram(sig_1d.reshape(-1, 1), fs=fs, nperseg=nperseg, noverlap=noverlap)
        Sxx = np.log1p(np.abs(Sxx))
        if Sxx.ndim == 1:
            Sxx = Sxx[:, None]
    except Exception:
        # Fallback: use the raw magnitude FFT reshaped into a 2D strip
        mag = np.log1p(np.abs(np.fft.rfft(sig_1d)))
        Sxx = np.tile(mag[:, None], (1, 2))

    zh = size / max(Sxx.shape[0], 1)
    zw = size / max(Sxx.shape[1], 1)
    img = zoom(Sxx, (zh, zw), order=1)
    img = img[:size, :size]
    if img.shape != (size, size):
        padded = np.zeros((size, size))
        padded[:img.shape[0], :img.shape[1]] = img
        img = padded

    mn, mx = img.min(), img.max()
    img = (img - mn) / (mx - mn + 1e-8)
    return img.astype(np.float32)


def make_spectrogram_batch(X_scaled: np.ndarray, timesteps: int, channels: int, size: int = 64, fs: int = 250) -> np.ndarray:
    """Convert a batch of flattened, scaled feature vectors into spectrogram
    images suitable for the 2D-CNN. Multi-channel samples are averaged across
    channels first to produce one representative time-series per sample."""
    n = X_scaled.shape[0]
    X3 = X_scaled.reshape((n, timesteps, channels))
    imgs = np.zeros((n, size, size, 1), dtype=np.float32)
    for i in range(n):
        sig = X3[i].mean(axis=1) if channels > 1 else X3[i, :, 0]
        imgs[i, :, :, 0] = spectrogram_image(sig, size=size, fs=fs)
    return imgs


def add_gaussian_noise(X: np.ndarray, noise_level: float = 0.01) -> np.ndarray:
    """Add Gaussian noise to signal for data augmentation."""
    noise = np.random.normal(0, noise_level * np.std(X, axis=0, keepdims=True), X.shape)
    return X + noise


def time_shift(X: np.ndarray, shift_max: int = 50) -> np.ndarray:
    """Randomly shift each sample along time axis by up to shift_max samples."""
    if X.ndim == 3:
        X_aug = np.zeros_like(X)
        for i in range(X.shape[0]):
            shift = np.random.randint(-shift_max, shift_max + 1)
            if shift > 0:
                X_aug[i, shift:, :] = X[i, :-shift, :]
            elif shift < 0:
                X_aug[i, :shift, :] = X[i, -shift:, :]
            else:
                X_aug[i] = X[i]
        return X_aug
    else:
        return X


def random_crop(X: np.ndarray, crop_frac: float = 0.9) -> np.ndarray:
    """Randomly crop time-series samples to crop_frac of original length and pad back."""
    if X.ndim != 3:
        return X
    n_samples, T, C = X.shape
    newT = int(T * crop_frac)
    X_out = np.zeros_like(X)
    for i in range(n_samples):
        start = np.random.randint(0, T - newT + 1)
        cropped = X[i, start:start + newT, :]
        pad_before = (T - newT) // 2
        pad_after = T - newT - pad_before
        X_out[i] = np.pad(cropped, ((pad_before, pad_after), (0, 0)), mode='constant')
    return X_out