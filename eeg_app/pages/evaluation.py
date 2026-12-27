"""Held-out test evaluation and prediction review."""

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from eeg_app.visualization.charts import classification_report_df, plot_confusion_matrix
from eeg_app.ui.rendering import show_chart


def render() -> None:
    st.header("Evaluation")
    predictions = st.session_state.y_test_pred
    if st.session_state.model is None or predictions is None:
        st.info("Train a model to review its held-out results.")
        return
    true_labels = st.session_state.y_test
    class_names = st.session_state.prepared["class_names"]
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average="weighted", zero_division=0
    )
    st.caption("Metrics below use the held-out test partition, which is excluded from training.")
    metrics = st.columns(4)
    metrics[0].metric("Accuracy", "{:.1%}".format(accuracy))
    metrics[1].metric("Weighted precision", "{:.1%}".format(precision))
    metrics[2].metric("Weighted recall", "{:.1%}".format(recall))
    metrics[3].metric("Weighted F1", "{:.1%}".format(f1))

    st.subheader("Per-class report")
    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(classification_report_df(report), width="stretch")
    st.subheader("Confusion matrix")
    show_chart(
        plot_confusion_matrix(confusion_matrix(true_labels, predictions), class_names)
    )
    st.subheader("Held-out predictions")
    rows = min(20, len(true_labels))
    sample = pd.DataFrame({
        "True label": [class_names[int(index)] for index in true_labels[:rows]],
        "Predicted label": [class_names[int(index)] for index in predictions[:rows]],
        "Correct": [
            bool(true_labels[index] == predictions[index]) for index in range(rows)
        ],
    })
    st.dataframe(sample, width="stretch", hide_index=True)
