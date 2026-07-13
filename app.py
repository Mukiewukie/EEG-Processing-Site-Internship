# app.py
"""
EEG Emotion Prediction App - Frontend UI
----------------------------------------
Streamlit frontend for EEG emotion classification pipeline.
Imports deep learning models and utilities from separate modules.
"""

import os
import io
import tempfile
import warnings
from typing import Tuple, Dict, Any, Optional, List

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# sklearn / imblearn / tensorflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)
from sklearn.manifold import TSNE
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# Import from local modules
from models import (
    build_1d_cnn, build_simple_2d_cnn, band_power_from_fft,
    compute_spectrogram, add_gaussian_noise, time_shift, random_crop,
    make_spectrogram_batch
)
from utils import (
    bytes_to_df, ensure_label_column, summarize_class_distribution,
    plot_confusion_matrix, classification_report_df, plot_training_history,
    plot_tsne, compute_roc_multi, generate_synthetic_eeg_dataset
)

# Silence warnings for cleaner output
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')


# ======================================================================
# INITIALIZE SESSION STATE
# ======================================================================
DEFAULT_STATE = {
    'data_df': None,
    'model': None,
    'history': None,
    'X_train_scaled': None,
    'X_test_scaled': None,
    'X_train_input': None,
    'X_test_input': None,
    'y_train': None,
    'y_test': None,
    'label_encoder': None,
    'class_names': None,
    'n_classes': None,
    'scaler': None,
    'detected_channels': None,
    'timesteps': None,
    'model_type': None,
    'trained_model_type': None,   # model type actually used for the current trained model
    'y_test_pred': None,
    'y_test_proba': None,
}
for key, default_val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_val

# ======================================================================
# UI: Header and Layout with Side Tabs
# ======================================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        color: white;
        padding: 2rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin-bottom: 2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 600;
        letter-spacing: -0.5px;
    }
    .muted {
        color: rgba(255, 255, 255, 0.8);
        font-size: 0.95rem;
        margin-top: 0.5rem;
        font-weight: 400;
    }
    .stButton > button {
        background: #2c3e50;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        transition: background 0.2s ease;
    }
    .stButton > button:hover {
        background: #34495e;
    }
    div[data-testid="stSidebar"] {
        background: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='main-header'>
    <h1>EEG Emotion Prediction</h1>
    <div class='muted'>Deep learning pipeline for EEG-based emotion classification</div>
</div>
""", unsafe_allow_html=True)

# Sidebar tab navigation
st.sidebar.title("Navigation")
app_tab = st.sidebar.radio("Select Section",
    ["Data & Preprocessing", "Model & Training", "Testing & Evaluation", "Visualization & Diagnostics", "Export Results"]
)

# ======================================================================
# TAB 1: DATA & PREPROCESSING
# ======================================================================
if app_tab == "Data & Preprocessing":
    st.header("Data & Preprocessing")

    upload_choice = st.sidebar.radio("Data source", ["Upload CSV", "Use sample dataset (synthetic)", "Load from URL"])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Preprocessing Options")
    use_augmentation = st.sidebar.checkbox("Apply data augmentation (time-shift + noise)", value=True)
    augment_times = st.sidebar.number_input("Augment times per minority sample", min_value=1, max_value=10, value=2)
    balance_method = st.sidebar.selectbox("Balancing method", ["smote", "undersample", "none"])
    split_test_size = st.sidebar.slider("Test size (fraction)", 0.1, 0.4, 0.2, 0.05)
    random_seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=42)

    # Load data based on choice
    data_df = None

    if upload_choice == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV (rows=samples, label column named 'label')", type=["csv"])
        if uploaded_file is not None:
            try:
                data_df = bytes_to_df(uploaded_file)
                st.success(f"Uploaded {uploaded_file.name} ({len(data_df)} rows)")
            except Exception as e:
                st.error(f"Could not read uploaded CSV: {e}")

    elif upload_choice == "Load from URL":
        csv_url = st.sidebar.text_input("CSV raw URL (GitHub/GDrive public link)")
        if csv_url:
            try:
                data_df = pd.read_csv(csv_url)
                st.sidebar.success(f"Loaded {len(data_df)} rows from URL")
            except Exception as e:
                st.sidebar.error(f"Failed to load URL: {e}")

    else:  # Synthetic dataset
        n_samples = st.sidebar.slider("Synthetic samples", 100, 5000, 800)
        n_features = st.sidebar.selectbox("Feature count", [32, 64, 128, 256])
        n_classes_choice = st.sidebar.selectbox("Number of emotions", [2, 3, 4, 5], index=2)
        n_classes_choice = int(n_classes_choice)
        data_df = generate_synthetic_eeg_dataset(n_samples, n_features, n_classes_choice)
        st.success(f"Generated synthetic dataset with {len(data_df)} samples and {n_classes_choice} classes")

    if data_df is not None:
        if not ensure_label_column(data_df):
            st.error("Dataset must contain a 'label' column.")
            st.stop()

        # Store in session state
        st.session_state.data_df = data_df

        # Show preview
        st.subheader("Data Preview & Class Distribution")
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.dataframe(data_df.head(), width='stretch')
        with col_b:
            class_counts = summarize_class_distribution(data_df['label'])
            fig = px.bar(x=class_counts.index, y=class_counts.values, labels={'x': 'Emotion', 'y': 'Count'},
                        title="Class Distribution")
            st.plotly_chart(fig, width='stretch')

        # Preprocessing
        st.markdown("### Balanced Data Preparation")
        np.random.seed(int(random_seed))
        tf.random.set_seed(int(random_seed))

        labels = data_df['label'].copy()
        features_df = data_df.drop(columns=['label']).copy()
        st.write(f"Feature matrix shape: {features_df.shape}")

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(labels)
        class_names = list(label_encoder.classes_)
        n_classes = len(class_names)
        st.write(f"Detected {n_classes} classes: {class_names}")

        # Auto-detect channels
        n_features = features_df.shape[1]
        possible_channels = [4, 8, 16, 32, 64]
        detected_channels = None
        for c in possible_channels:
            if n_features % c == 0 and n_features // c >= 8:
                detected_channels = c
                break
        if detected_channels is None:
            detected_channels = 1
        timesteps = n_features // detected_channels

        st.write(f"Auto-detected channels: {detected_channels}, timesteps: {timesteps}")

        X = features_df.values.astype(np.float32)
        y = y_encoded

        # Check imbalance
        counts = np.bincount(y)
        imbalance_ratio = float(counts.max() / (counts.min() + 1e-8))
        st.write(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}")

        # Apply balancing
        st.markdown("### Balancing")
        st.write(f"Selected method: {balance_method}")
        if balance_method == "smote":
            st.write("Applying SMOTE...")
            smote = SMOTE(random_state=int(random_seed))
            X_bal, y_bal = smote.fit_resample(X, y)
            st.write("After SMOTE:", pd.Series(y_bal).value_counts().to_dict())
        elif balance_method == "undersample":
            st.write("Applying Random Undersampling...")
            rus = RandomUnderSampler(random_state=int(random_seed))
            X_bal, y_bal = rus.fit_resample(X, y)
            st.write("After undersampling:", pd.Series(y_bal).value_counts().to_dict())
        else:
            st.write("No balancing applied.")
            X_bal, y_bal = X, y

        # Apply augmentation
        if use_augmentation:
            st.markdown("### Data Augmentation")
            st.write(f"Augmenting minority classes {augment_times} times each")
            if detected_channels == 1:
                X3 = X_bal.reshape((X_bal.shape[0], timesteps, 1))
            else:
                X3 = X_bal.reshape((X_bal.shape[0], timesteps, detected_channels))

            augmented_samples = []
            augmented_labels = []
            for cls in np.unique(y_bal):
                idx = np.where(y_bal == cls)[0]
                for i in idx:
                    base = X3[i:i+1, :, :]
                    for k in range(augment_times):
                        aug = add_gaussian_noise(base, noise_level=0.02)
                        aug = time_shift(aug, shift_max=max(1, timesteps // 20))
                        aug = random_crop(aug, crop_frac=0.95)
                        augmented_samples.append(aug[0])
                        augmented_labels.append(cls)

            if len(augmented_samples) > 0:
                X_aug = np.vstack([np.expand_dims(s, 0) for s in augmented_samples])
                X3_new = np.concatenate([X3, X_aug], axis=0)
                y_bal = np.concatenate([y_bal, np.array(augmented_labels)], axis=0)
                X_bal = X3_new.reshape((X3_new.shape[0], -1))
                st.write(f"Added {len(augmented_samples)} augmented samples")

        st.subheader("Post-Processing Distribution")
        st.write(pd.Series(y_bal).value_counts().sort_index().to_frame('count'))

        # Dataset split
        st.markdown("### Dataset Splitting (Stratified 80/20)")
        test_size = float(split_test_size)
        X_train, X_test, y_train, y_test = train_test_split(
            X_bal, y_bal, test_size=test_size, random_state=int(random_seed), stratify=y_bal
        )
        st.write(f"Train samples: {len(X_train)} - Test samples: {len(X_test)}")

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Store in session state - this is the actual fix: feature matrices are now
        # persisted so the Model & Training tab can use real data instead of placeholders.
        st.session_state.label_encoder = label_encoder
        st.session_state.class_names = class_names
        st.session_state.n_classes = n_classes
        st.session_state.detected_channels = detected_channels
        st.session_state.timesteps = timesteps
        st.session_state.scaler = scaler
        st.session_state.X_train_scaled = X_train_scaled
        st.session_state.X_test_scaled = X_test_scaled
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test

        # Clear any previously trained model since the underlying data changed
        st.session_state.model = None
        st.session_state.history = None
        st.session_state.y_test_pred = None
        st.session_state.y_test_proba = None

        st.info("Data preprocessing complete! Go to 'Model & Training' tab to build and train your model.")

# ======================================================================
# TAB 2: MODEL & TRAINING
# ======================================================================
elif app_tab == "Model & Training":
    st.header("Model & Training")

    if st.session_state.X_train_scaled is None:
        st.warning("Please load and preprocess data in the 'Data & Preprocessing' tab first.")
    else:
        st.sidebar.markdown("### Model & Training Settings")
        model_type = st.sidebar.selectbox("Model type", ["1D-CNN (raw signals)", "2D-CNN (spectrogram)"])
        epochs = st.sidebar.slider("Epochs", 5, 200, 30)
        batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32, 64], index=2)
        early_stop = st.sidebar.checkbox("Early stopping", value=True)
        patience = st.sidebar.number_input("Early stop patience", min_value=2, max_value=30, value=8)
        learning_rate = st.sidebar.number_input("Learning rate", value=0.001, format="%.5f")
        random_seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=42)

        st.session_state.model_type = model_type

        np.random.seed(int(random_seed))
        tf.random.set_seed(int(random_seed))

        detected_channels = st.session_state.detected_channels
        timesteps = st.session_state.timesteps
        n_classes = st.session_state.n_classes
        X_train_scaled = st.session_state.X_train_scaled
        X_test_scaled = st.session_state.X_test_scaled
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test

        st.write(f"Preparing **{model_type}** model...")

        if model_type.startswith("1D"):
            input_shape = (timesteps, detected_channels)
            st.write(f"Model input shape: {input_shape}")
            model = build_1d_cnn(input_shape, n_classes, learning_rate=float(learning_rate))
        else:
            input_shape = (64, 64, 1)
            st.write(f"Model input shape: {input_shape} (spectrograms computed from your signal, channel-averaged)")
            model = build_simple_2d_cnn(input_shape, n_classes, learning_rate=float(learning_rate))

        with st.expander("Model architecture summary"):
            summary_lines = []
            model.summary(print_fn=lambda x: summary_lines.append(x))
            st.code("\n".join(summary_lines))

        st.session_state.model = model

        # Training button
        if st.button("Train Model", type="primary"):
            st.info("Preparing data for training...")

            # Reshape inputs according to model type
            if model_type.startswith("1D"):
                X_train_input = X_train_scaled.reshape((X_train_scaled.shape[0], timesteps, detected_channels))
                X_test_input = X_test_scaled.reshape((X_test_scaled.shape[0], timesteps, detected_channels))
            else:
                with st.spinner("Computing spectrograms..."):
                    X_train_input = make_spectrogram_batch(X_train_scaled, timesteps, detected_channels)
                    X_test_input = make_spectrogram_batch(X_test_scaled, timesteps, detected_channels)

            y_train_cat = to_categorical(y_train, num_classes=n_classes)
            y_test_cat = to_categorical(y_test, num_classes=n_classes)

            progress_text = st.empty()
            progress_bar = st.progress(0)

            class StreamlitProgressCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    logs = logs or {}
                    pct = int(((epoch + 1) / epochs) * 100)
                    progress_bar.progress(min(pct, 100))
                    msg = (f"Epoch {epoch + 1}/{epochs} - loss: {logs.get('loss', 0):.4f} "
                           f"- accuracy: {logs.get('accuracy', 0):.4f} "
                           f"- val_loss: {logs.get('val_loss', 0):.4f} "
                           f"- val_accuracy: {logs.get('val_accuracy', 0):.4f}")
                    progress_text.text(msg)

            callbacks = []
            if early_stop:
                callbacks.append(EarlyStopping(monitor='val_loss', patience=int(patience), restore_best_weights=True))
            callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6))
            callbacks.append(StreamlitProgressCallback())

            history = model.fit(
                X_train_input, y_train_cat,
                validation_data=(X_test_input, y_test_cat),
                epochs=int(epochs),
                batch_size=int(batch_size),
                callbacks=callbacks,
                verbose=0
            )

            # Evaluate immediately so downstream tabs have something to show
            y_test_proba = model.predict(X_test_input, verbose=0)
            y_test_pred = np.argmax(y_test_proba, axis=1)

            st.session_state.model = model
            st.session_state.history = history
            st.session_state.X_train_input = X_train_input
            st.session_state.X_test_input = X_test_input
            st.session_state.trained_model_type = model_type
            st.session_state.y_test_pred = y_test_pred
            st.session_state.y_test_proba = y_test_proba

            final_val_acc = history.history.get('val_accuracy', [0])[-1]
            st.success(f"Training complete! Final validation accuracy: {final_val_acc:.2%}")
            st.plotly_chart(plot_training_history(history), width='stretch')

# ======================================================================
# TAB 3: TESTING & EVALUATION
# ======================================================================
elif app_tab == "Testing & Evaluation":
    st.header("Testing & Evaluation")

    if st.session_state.model is None or st.session_state.y_test_pred is None:
        st.warning("Please train a model in the 'Model & Training' tab first.")
    else:
        y_test = st.session_state.y_test
        y_pred = st.session_state.y_test_pred
        class_names = st.session_state.class_names

        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)

        st.subheader("Overall Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{acc:.2%}")
        col2.metric("Precision (weighted)", f"{precision:.2%}")
        col3.metric("Recall (weighted)", f"{recall:.2%}")
        col4.metric("F1-score (weighted)", f"{f1:.2%}")

        st.subheader("Per-Class Report")
        report = classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        st.dataframe(classification_report_df(report), width='stretch')

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        st.plotly_chart(plot_confusion_matrix(cm, class_names), width='stretch')

        st.subheader("Sample Predictions")
        n_show = min(20, len(y_test))
        sample_df = pd.DataFrame({
            'True Label': [class_names[i] for i in y_test[:n_show]],
            'Predicted Label': [class_names[i] for i in y_pred[:n_show]],
            'Correct': [class_names[y_test[i]] == class_names[y_pred[i]] for i in range(n_show)]
        })
        st.dataframe(sample_df, width='stretch')

# ======================================================================
# TAB 4: VISUALIZATION & DIAGNOSTICS
# ======================================================================
elif app_tab == "Visualization & Diagnostics":
    st.header("Visualization & Diagnostics")

    if st.session_state.model is None or st.session_state.X_test_input is None:
        st.warning("Please complete training in the 'Model & Training' tab first.")
    else:
        history = st.session_state.history
        X_test_input = st.session_state.X_test_input
        y_test = st.session_state.y_test
        y_test_proba = st.session_state.y_test_proba
        class_names = st.session_state.class_names
        n_classes = st.session_state.n_classes

        if history is not None:
            st.subheader("Training History")
            st.plotly_chart(plot_training_history(history), width='stretch')

        st.subheader("t-SNE Embedding of Test Samples")
        with st.spinner("Computing t-SNE projection..."):
            X_flat = X_test_input.reshape((X_test_input.shape[0], -1))
            perplexity = max(5, min(30, X_flat.shape[0] // 3))
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            emb = tsne.fit_transform(X_flat)
            label_strs = [class_names[i] for i in y_test]
            st.plotly_chart(plot_tsne(emb, label_strs, class_names), width='stretch')

        st.subheader("ROC Curves (One-vs-Rest)")
        y_test_cat = to_categorical(y_test, num_classes=n_classes)
        fpr, tpr, roc_auc = compute_roc_multi(y_test_cat, y_test_proba, n_classes)
        roc_fig = go.Figure()
        for i in range(n_classes):
            roc_fig.add_trace(go.Scatter(
                x=fpr[i], y=tpr[i], mode='lines',
                name=f"{class_names[i]} (AUC={roc_auc[i]:.2f})"
            ))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Chance', line=dict(dash='dash')))
        roc_fig.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate', height=500)
        st.plotly_chart(roc_fig, width='stretch')

        st.subheader("Band Power Diagnostic (random test sample)")
        detected_channels = st.session_state.detected_channels
        timesteps = st.session_state.timesteps
        idx = np.random.randint(0, X_test_input.shape[0])
        if st.session_state.trained_model_type and st.session_state.trained_model_type.startswith("1D"):
            sig = X_test_input[idx]  # (timesteps, channels)
        else:
            X_test_scaled = st.session_state.X_test_scaled
            sig = X_test_scaled[idx].reshape(timesteps, detected_channels)
        band_powers = band_power_from_fft(sig)
        bp_df = pd.DataFrame({'Band': list(band_powers.keys()), 'Relative Power': list(band_powers.values())})
        st.plotly_chart(px.bar(bp_df, x='Band', y='Relative Power', title=f"Sample #{idx} - True label: {class_names[y_test[idx]]}"),
                         width='stretch')

# ======================================================================
# TAB 5: EXPORT RESULTS
# ======================================================================
elif app_tab == "Export Results":
    st.header("Export & Save")

    if st.session_state.model is not None:
        st.subheader("Model")
        if st.button("Prepare Model Download (.h5)"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".h5")
            st.session_state.model.save(tmp.name)
            tmp.close()
            with open(tmp.name, 'rb') as f:
                st.download_button("Click to download model", f, file_name="eeg_emotion_model.h5")

        if st.session_state.y_test_pred is not None:
            st.subheader("Predictions")
            class_names = st.session_state.class_names
            y_test = st.session_state.y_test
            y_pred = st.session_state.y_test_pred
            pred_df = pd.DataFrame({
                'true_label': [class_names[i] for i in y_test],
                'predicted_label': [class_names[i] for i in y_pred],
            })
            csv_bytes = pred_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download predictions (.csv)", csv_bytes, file_name="test_predictions.csv", mime="text/csv")

            report = classification_report(
                y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
            )
            report_df = classification_report_df(report)
            report_csv = report_df.to_csv().encode('utf-8')
            st.download_button("Download classification report (.csv)", report_csv, file_name="classification_report.csv", mime="text/csv")
        else:
            st.info("Train and evaluate a model to unlock prediction/report exports.")
    else:
        st.info("Train a model first to export it.")

st.markdown("---")
st.caption("EEG Emotion Prediction Pipeline")