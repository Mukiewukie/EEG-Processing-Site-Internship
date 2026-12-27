"""CNN configuration and model training workflow."""

import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split

from eeg_app.processing.spectral import make_spectrogram_batch
from eeg_app.services.runtime import check_tensorflow_runtime
from eeg_app.ui.rendering import show_chart
from eeg_app.visualization.charts import plot_training_history


def _model_inputs(kind, X_scaled, timesteps, channels):
    if kind.startswith("1D"):
        return X_scaled.reshape((X_scaled.shape[0], timesteps, channels))
    return make_spectrogram_batch(X_scaled, timesteps, channels)


def render() -> None:
    st.header("Model training")
    prepared = st.session_state.prepared
    if prepared is None:
        st.info("Prepare a dataset first in Data & preprocessing.")
        return
    with st.spinner("Checking the TensorFlow runtime…"):
        runtime_error = check_tensorflow_runtime()
    if runtime_error:
        st.error("Model training is unavailable because TensorFlow could not start in this Python environment.")
        with st.expander("Runtime details"):
            st.code(runtime_error, language="text")
        return
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical
    from eeg_app.processing.models import build_1d_cnn, build_simple_2d_cnn

    kind = st.sidebar.selectbox("Architecture", ["1D-CNN · feature sequence", "2D-CNN · spectrogram"])
    epochs = st.sidebar.slider("Epochs", 5, 200, 30)
    batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32, 64], index=2)
    early_stop = st.sidebar.checkbox("Early stopping", value=True)
    patience = st.sidebar.number_input("Patience", min_value=2, max_value=30, value=8)
    learning_rate = st.sidebar.number_input("Learning rate", value=0.001, format="%.5f")
    random_seed = st.sidebar.number_input("Training seed", min_value=0, max_value=99999, value=42)

    channels = prepared["detected_channels"]
    timesteps = prepared["timesteps"]
    class_count = prepared["n_classes"]
    input_shape = (timesteps, channels) if kind.startswith("1D") else (64, 64, 1)
    st.subheader("Configuration")
    config_left, config_right = st.columns(2)
    config_left.write("**Architecture**  \n{}".format(kind))
    config_right.write("**Input shape**  \n{}".format(input_shape))
    st.caption("The model keeps the existing convolution, pooling, and dropout layers.")

    with st.expander("Layer summary"):
        preview = (
            build_1d_cnn(input_shape, class_count, learning_rate=float(learning_rate))
            if kind.startswith("1D")
            else build_simple_2d_cnn(input_shape, class_count, learning_rate=float(learning_rate))
        )
        lines = []
        preview.summary(print_fn=lines.append)
        st.code("\n".join(lines), language="text")
        del preview

    if st.session_state.model is not None:
        st.info("A trained {} is available for evaluation.".format(st.session_state.trained_model_type))
    if not st.button("Train model", type="primary"):
        return

    np.random.seed(int(random_seed))
    tf.random.set_seed(int(random_seed))
    with st.spinner("Preparing model inputs…"):
        X_train_full = _model_inputs(
            kind, prepared["X_train_scaled"], timesteps, channels
        )
        X_test_input = _model_inputs(
            kind, prepared["X_test_scaled"], timesteps, channels
        )
    y_train_full = prepared["y_train"]
    y_test = prepared["y_test"]
    try:
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_train_full,
            y_train_full,
            test_size=0.1,
            random_state=int(random_seed),
            stratify=y_train_full,
        )
    except ValueError as exc:
        st.error("Could not create a stratified validation set: {}".format(exc))
        return

    model = (
        build_1d_cnn(input_shape, class_count, learning_rate=float(learning_rate))
        if kind.startswith("1D")
        else build_simple_2d_cnn(input_shape, class_count, learning_rate=float(learning_rate))
    )
    train_labels = to_categorical(y_train, num_classes=class_count)
    validation_labels = to_categorical(y_validation, num_classes=class_count)
    progress_text = st.empty()
    progress_bar = st.progress(0)

    class ProgressCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            progress_bar.progress(min(int((epoch + 1) / int(epochs) * 100), 100))
            progress_text.text(
                "Epoch {}/{} · loss {:.4f} · accuracy {:.4f} · val loss {:.4f} · val accuracy {:.4f}".format(
                    epoch + 1,
                    epochs,
                    logs.get("loss", 0),
                    logs.get("accuracy", 0),
                    logs.get("val_loss", 0),
                    logs.get("val_accuracy", 0),
                )
            )

    callbacks = []
    if early_stop:
        callbacks.append(EarlyStopping(
            monitor="val_loss", patience=int(patience), restore_best_weights=True
        ))
    callbacks.extend([
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
        ProgressCallback(),
    ])
    history = model.fit(
        X_train,
        train_labels,
        validation_data=(X_validation, validation_labels),
        epochs=int(epochs),
        batch_size=int(batch_size),
        callbacks=callbacks,
        verbose=0,
    )
    probabilities = model.predict(X_test_input, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    st.session_state.model = model
    st.session_state.history = history
    st.session_state.X_train_input = X_train_full
    st.session_state.X_test_input = X_test_input
    st.session_state.y_train = y_train_full
    st.session_state.y_test = y_test
    st.session_state.trained_model_type = kind
    st.session_state.y_test_pred = predictions
    st.session_state.y_test_proba = probabilities
    final_validation = history.history.get("val_accuracy", [0])[-1]
    st.success("Training complete. Validation accuracy: {:.1%}".format(final_validation))
    show_chart(plot_training_history(history))
