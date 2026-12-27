"""Deterministic synthetic feature-table generation for workflow previews."""

from typing import Optional

import numpy as np
import pandas as pd


def generate_synthetic_eeg_dataset(
    n_samples: int,
    n_features: int,
    n_classes: int,
    random_seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate clearly synthetic class-clustered feature rows.

    This is workflow demonstration data, not measured or physiologically
    validated EEG. As in the original implementation, rows per class are
    ``n_samples // n_classes``.
    """
    rng = np.random.RandomState(random_seed)
    samples = []
    labels = []
    count = n_samples // n_classes
    for class_index in range(n_classes):
        center = rng.uniform(-1, 1, size=n_features)
        for _ in range(count):
            samples.append(center + rng.normal(scale=0.5, size=n_features))
            labels.append("emotion_{}".format(class_index))
    data = pd.DataFrame(
        np.vstack(samples), columns=["f{}".format(i) for i in range(n_features)]
    )
    data["label"] = labels
    return data
