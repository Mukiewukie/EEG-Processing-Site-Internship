"""Keep the old model imports working while code moves into ``eeg_app``."""

from eeg_app.processing.augmentation import add_gaussian_noise, random_crop, time_shift
from eeg_app.processing.models import build_1d_cnn, build_simple_2d_cnn
from eeg_app.processing.spectral import (
    band_power_from_fft,
    compute_spectrogram,
    make_spectrogram_batch,
    spectrogram_image,
)

__all__ = [
    "add_gaussian_noise",
    "band_power_from_fft",
    "build_1d_cnn",
    "build_simple_2d_cnn",
    "compute_spectrogram",
    "make_spectrogram_batch",
    "random_crop",
    "spectrogram_image",
    "time_shift",
]
