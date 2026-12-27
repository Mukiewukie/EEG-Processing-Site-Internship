"""Small wrappers around scikit-learn evaluation calculations."""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import auc, roc_curve


def compute_roc_multi(
    y_true: np.ndarray, y_score: np.ndarray, n_classes: int
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float]]:
    """Compute one-vs-rest ROC curves and area for each class."""
    false_positive_rate = {}
    true_positive_rate = {}
    area = {}
    for class_index in range(n_classes):
        false_positive_rate[class_index], true_positive_rate[class_index], _ = roc_curve(
            y_true[:, class_index], y_score[:, class_index]
        )
        area[class_index] = auc(
            false_positive_rate[class_index], true_positive_rate[class_index]
        )
    return false_positive_rate, true_positive_rate, area
