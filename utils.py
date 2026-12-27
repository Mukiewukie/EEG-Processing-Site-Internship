"""Keep the old data and chart imports working while code moves into ``eeg_app``."""

from eeg_app.analysis.metrics import compute_roc_multi
from eeg_app.data.csv import bytes_to_df, ensure_label_column, summarize_class_distribution
from eeg_app.data.synthetic import generate_synthetic_eeg_dataset
from eeg_app.visualization.charts import (
    classification_report_df,
    plot_confusion_matrix,
    plot_training_history,
    plot_tsne as _plot_tsne,
)


def plot_tsne(embedding, labels, class_names=None):
    """Keep the original three-argument call signature for existing scripts."""
    return _plot_tsne(embedding, labels)


__all__ = [
    "bytes_to_df",
    "classification_report_df",
    "compute_roc_multi",
    "ensure_label_column",
    "generate_synthetic_eeg_dataset",
    "plot_confusion_matrix",
    "plot_training_history",
    "plot_tsne",
    "summarize_class_distribution",
]
