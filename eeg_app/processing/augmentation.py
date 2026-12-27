"""Small time-series transforms used to augment training data."""

import numpy as np


def add_gaussian_noise(X: np.ndarray, noise_level: float = 0.01) -> np.ndarray:
    """Add Gaussian noise scaled to the signal's standard deviation."""
    noise = np.random.normal(0, noise_level * np.std(X, axis=0, keepdims=True), X.shape)
    return X + noise


def time_shift(X: np.ndarray, shift_max: int = 50) -> np.ndarray:
    """Shift each sample along time, filling the uncovered edge with zeroes."""
    if X.ndim == 3:
        augmented = np.zeros_like(X)
        for i in range(X.shape[0]):
            shift = np.random.randint(-shift_max, shift_max + 1)
            if shift > 0:
                augmented[i, shift:, :] = X[i, :-shift, :]
            elif shift < 0:
                augmented[i, :shift, :] = X[i, -shift:, :]
            else:
                augmented[i] = X[i]
        return augmented
    return X


def random_crop(X: np.ndarray, crop_frac: float = 0.9) -> np.ndarray:
    """Take a random shorter slice and pad it back to the same length."""
    if X.ndim != 3:
        return X
    n_samples, timesteps, channels = X.shape
    cropped_length = int(timesteps * crop_frac)
    output = np.zeros_like(X)
    for i in range(n_samples):
        start = np.random.randint(0, timesteps - cropped_length + 1)
        cropped = X[i, start:start + cropped_length, :]
        pad_before = (timesteps - cropped_length) // 2
        pad_after = timesteps - cropped_length - pad_before
        output[i] = np.pad(cropped, ((pad_before, pad_after), (0, 0)), mode="constant")
    return output
