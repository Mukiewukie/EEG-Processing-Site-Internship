"""Training curves, class ROC, embedding, and an explicitly qualified FFT view."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.manifold import TSNE

from eeg_app.analysis.metrics import compute_roc_multi
from eeg_app.processing.spectral import band_power_from_fft
from eeg_app.ui.rendering import show_chart
from eeg_app.visualization.charts import plot_roc, plot_training_history, plot_tsne


def render() -> None:
    st.header("Diagnostics")
    if st.session_state.model is None or st.session_state.X_test_input is None:
        st.info("Train a model to view diagnostic plots.")
        return
    from tensorflow.keras.utils import to_categorical

    history = st.session_state.history
    X_test_input = st.session_state.X_test_input
    y_test = st.session_state.y_test
    probabilities = st.session_state.y_test_proba
    prepared = st.session_state.prepared
    class_names = prepared["class_names"]
    class_count = prepared["n_classes"]

    if history is not None:
        st.subheader("Training history")
        show_chart(plot_training_history(history))

    st.subheader("t-SNE of held-out model inputs")
    flattened = X_test_input.reshape((X_test_input.shape[0], -1))
    if flattened.shape[0] < 3:
        st.info("At least three held-out samples are needed for a 2D t-SNE view.")
    else:
        perplexity = min(30.0, max(1.0, (flattened.shape[0] - 1) / 3.0))
        with st.spinner("Computing t-SNE projection…"):
            embedding = TSNE(
                n_components=2, random_state=42, perplexity=perplexity
            ).fit_transform(flattened)
        label_names = [class_names[int(index)] for index in y_test]
        show_chart(plot_tsne(embedding, label_names))

    st.subheader("One-vs-rest ROC")
    y_test_one_hot = to_categorical(y_test, num_classes=class_count)
    false_positive_rate, true_positive_rate, area = compute_roc_multi(
        y_test_one_hot, probabilities, class_count
    )
    show_chart(plot_roc(false_positive_rate, true_positive_rate, area, class_names))

    st.subheader("FFT feature diagnostic")
    st.caption(
        "This applies the existing 250 Hz FFT bands to one held-out model-input row. "
        "The app accepts tabular features and has no raw-signal metadata, so these "
        "values are not physical EEG band-power measurements unless the input columns "
        "represent time samples at 250 Hz."
    )
    channels = prepared["detected_channels"]
    timesteps = prepared["timesteps"]
    sample_index = int(np.random.RandomState(42).randint(0, len(y_test)))
    if st.session_state.trained_model_type.startswith("1D"):
        signal = X_test_input[sample_index]
    else:
        signal = prepared["X_test_scaled"][sample_index].reshape(timesteps, channels)
    powers = band_power_from_fft(signal)
    band_data = pd.DataFrame({"Band": list(powers), "Relative power": list(powers.values())})
    figure = px.bar(band_data, x="Band", y="Relative power")
    figure.update_layout(template="plotly_white", height=320, showlegend=False)
    show_chart(figure)
