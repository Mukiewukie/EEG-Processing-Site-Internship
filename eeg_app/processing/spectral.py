"""FFT band power and spectrogram transforms for feature sequences."""

from typing import Dict, Tuple

import numpy as np
from matplotlib import mlab


def band_power_from_fft(sig: np.ndarray, fs: int = 250) -> Dict[str, float]:
    """Return each band's share of the total FFT power."""
    if sig.ndim == 1:
        sig = sig[:, None]
    n = sig.shape[0]
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig, axis=0)) ** 2) / n
    bands = {
        "Delta (0.5-4Hz)": (0.5, 4),
        "Theta (4-8Hz)": (4, 8),
        "Alpha (8-13Hz)": (8, 13),
        "Beta (13-30Hz)": (13, 30),
        "Gamma (30-100Hz)": (30, 100),
    }
    powers = {}
    total = 0.0
    for name, (low, high) in bands.items():
        indices = np.logical_and(freqs >= low, freqs <= high)
        power = psd[indices, :].mean()
        powers[name] = float(power)
        total += power
    if total > 0:
        for name in powers:
            powers[name] = powers[name] / total
    return powers


def compute_spectrogram(
    sig: np.ndarray, fs: int = 250, nperseg: int = 256, noverlap: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a spectrogram, averaging channel spectra when needed."""
    if sig.ndim == 2 and sig.shape[1] > 1:
        spectra = []
        for channel in range(sig.shape[1]):
            spectrum, freqs, times = mlab.specgram(
                sig[:, channel], NFFT=nperseg, Fs=fs, noverlap=noverlap
            )
            spectra.append(spectrum)
        return freqs, times, np.mean(np.stack(spectra, axis=0), axis=0)
    channel_signal = sig.flatten()
    spectrum, freqs, times = mlab.specgram(
        channel_signal, NFFT=nperseg, Fs=fs, noverlap=noverlap
    )
    return freqs, times, spectrum


def spectrogram_image(sig_1d: np.ndarray, size: int = 64, fs: int = 250) -> np.ndarray:
    """Turn one signal into a normalized square image for the 2D CNN."""
    from scipy.ndimage import zoom

    length = len(sig_1d)
    nperseg = min(size, max(4, length))
    if nperseg > length:
        nperseg = length
    noverlap = max(0, nperseg // 2)
    if noverlap >= nperseg:
        noverlap = nperseg - 1
    try:
        _, _, spectrum = compute_spectrogram(
            sig_1d.reshape(-1, 1), fs=fs, nperseg=nperseg, noverlap=noverlap
        )
        spectrum = np.log1p(np.abs(spectrum))
        if spectrum.ndim == 1:
            spectrum = spectrum[:, None]
    except Exception:
        magnitude = np.log1p(np.abs(np.fft.rfft(sig_1d)))
        spectrum = np.tile(magnitude[:, None], (1, 2))
    resized = zoom(
        spectrum,
        (size / max(spectrum.shape[0], 1), size / max(spectrum.shape[1], 1)),
        order=1,
    )
    image = resized[:size, :size]
    if image.shape != (size, size):
        padded = np.zeros((size, size))
        padded[:image.shape[0], :image.shape[1]] = image
        image = padded
    minimum, maximum = image.min(), image.max()
    image = (image - minimum) / (maximum - minimum + 1e-8)
    return image.astype(np.float32)


def make_spectrogram_batch(
    X_scaled: np.ndarray, timesteps: int, channels: int, size: int = 64, fs: int = 250
) -> np.ndarray:
    """Build one channel-averaged spectrogram image for each row."""
    n_samples = X_scaled.shape[0]
    reshaped = X_scaled.reshape((n_samples, timesteps, channels))
    images = np.zeros((n_samples, size, size, 1), dtype=np.float32)
    for i in range(n_samples):
        signal = reshaped[i].mean(axis=1) if channels > 1 else reshaped[i, :, 0]
        images[i, :, :, 0] = spectrogram_image(signal, size=size, fs=fs)
    return images
