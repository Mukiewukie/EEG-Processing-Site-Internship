"""Download trained models and held-out result tables."""

import os
import tempfile

import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report

from eeg_app.visualization.charts import classification_report_df


def _model_bytes(model) -> bytes:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as temporary:
            temporary_path = temporary.name
        model.save(temporary_path)
        with open(temporary_path, "rb") as model_file:
            return model_file.read()
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def render() -> None:
    st.header("Export")
    model = st.session_state.model
    if model is None:
        st.info("Train a model before exporting results.")
        return
    st.subheader("Model")
    st.download_button(
        "Download Keras model (.h5)",
        data=_model_bytes(model),
        file_name="eeg_feature_classifier.h5",
        mime="application/x-hdf5",
    )
    predictions = st.session_state.y_test_pred
    if predictions is None:
        st.info("Prediction exports become available after training finishes.")
        return
    class_names = st.session_state.prepared["class_names"]
    true_labels = st.session_state.y_test
    prediction_table = pd.DataFrame({
        "true_label": [class_names[int(index)] for index in true_labels],
        "predicted_label": [class_names[int(index)] for index in predictions],
    })
    st.subheader("Held-out predictions")
    st.download_button(
        "Download predictions (.csv)",
        data=prediction_table.to_csv(index=False).encode("utf-8"),
        file_name="test_predictions.csv",
        mime="text/csv",
    )
    report = classification_report(
        true_labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    st.download_button(
        "Download classification report (.csv)",
        data=classification_report_df(report).to_csv().encode("utf-8"),
        file_name="classification_report.csv",
        mime="text/csv",
    )
