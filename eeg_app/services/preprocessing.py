"""Split and prepare a labeled feature table for training."""

from typing import Any, Dict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from eeg_app.data.csv import validate_feature_table
from eeg_app.processing.augmentation import add_gaussian_noise, random_crop, time_shift


def detect_shape(n_features: int) -> tuple:
    """Choose a channel count that divides the feature columns cleanly."""
    detected_channels = None
    for channel_count in [4, 8, 16, 32, 64]:
        if n_features % channel_count == 0 and n_features // channel_count >= 8:
            detected_channels = channel_count
            break
    if detected_channels is None:
        detected_channels = 1
    return detected_channels, n_features // detected_channels


def _augment_training_data(
    features: np.ndarray,
    labels: np.ndarray,
    timesteps: int,
    channels: int,
    augment_times: int,
) -> tuple:
    """Add the configured noisy, shifted, and cropped copies of each row."""
    shaped = features.reshape((features.shape[0], timesteps, channels))
    augmented_samples = []
    augmented_labels = []
    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        for index in indices:
            base = shaped[index:index + 1, :, :]
            for _ in range(augment_times):
                augmented = add_gaussian_noise(base, noise_level=0.02)
                augmented = time_shift(augmented, shift_max=max(1, timesteps // 20))
                augmented = random_crop(augmented, crop_frac=0.95)
                augmented_samples.append(augmented[0])
                augmented_labels.append(class_id)
    if not augmented_samples:
        return features, labels
    augmented = np.stack(augmented_samples, axis=0)
    combined = np.concatenate([shaped, augmented], axis=0)
    combined_labels = np.concatenate([labels, np.asarray(augmented_labels)], axis=0)
    return combined.reshape((combined.shape[0], -1)), combined_labels


def prepare_dataset(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_seed: int = 42,
    balance_method: str = "smote",
    use_augmentation: bool = True,
    augment_times: int = 2,
) -> Dict[str, Any]:
    """Split the data, then balance and augment training rows only."""
    validate_feature_table(data)
    if balance_method not in ("smote", "undersample", "none"):
        raise ValueError("Choose SMOTE, undersampling, or no balancing.")
    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")
    if augment_times < 1:
        raise ValueError("Augmentation count must be at least one.")

    feature_names = list(data.drop(columns=["label"]).columns)
    encoder = LabelEncoder()
    labels = encoder.fit_transform(data["label"])
    features = data[feature_names].to_numpy(dtype=np.float32)
    channels, timesteps = detect_shape(features.shape[1])

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=float(test_size),
            random_state=int(random_seed),
            stratify=labels,
        )
    except ValueError as exc:
        raise ValueError(
            "A stratified split needs enough rows in every class. Add more rows "
            "per label or choose a larger test fraction."
        ) from exc

    train_counts_before = np.bincount(y_train, minlength=len(encoder.classes_))
    if balance_method == "smote":
        try:
            X_train, y_train = SMOTE(random_state=int(random_seed)).fit_resample(
                X_train, y_train
            )
        except ValueError as exc:
            raise ValueError(
                "SMOTE needs at least six training rows in each minority class. "
                "Add data, choose undersampling, or disable balancing."
            ) from exc
    elif balance_method == "undersample":
        X_train, y_train = RandomUnderSampler(
            random_state=int(random_seed)
        ).fit_resample(X_train, y_train)

    if use_augmentation:
        np.random.seed(int(random_seed))
        X_train, y_train = _augment_training_data(
            X_train,
            y_train,
            timesteps=timesteps,
            channels=channels,
            augment_times=int(augment_times),
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return {
        "feature_names": feature_names,
        "label_encoder": encoder,
        "class_names": list(encoder.classes_),
        "n_classes": len(encoder.classes_),
        "detected_channels": channels,
        "timesteps": timesteps,
        "scaler": scaler,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_test_raw": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_counts_before": train_counts_before,
        "train_counts_after": np.bincount(y_train, minlength=len(encoder.classes_)),
        "test_counts": np.bincount(y_test, minlength=len(encoder.classes_)),
        "balance_method": balance_method,
        "augmentation_enabled": bool(use_augmentation),
        "augment_times": int(augment_times),
        "test_size": float(test_size),
        "random_seed": int(random_seed),
    }
