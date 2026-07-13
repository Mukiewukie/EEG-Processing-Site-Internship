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
    compute_spectrogram, add_gaussian_noise, time_shift, random_crop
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
for key in ['data_df', 'model', 'history', 'X_train_input', 'X_test_input', 
            'y_train', 'y_test', 'label_encoder', 'class_names', 'n_classes', 
            'scaler', 'detected_channels', 'timesteps', 'model_type']:
    if key not in st.session_state:
        st.session_state[key] = None

# ======================================================================
# UI: Header and Layout with Side Tabs
# ======================================================================
# Professional CSS styling for modern UI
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
        n_classes = st.sidebar.selectbox("Number of emotions", [2, 3, 4, 5], index=2)
        
        
        n_classes = int(n_classes)
        data_df = generate_synthetic_eeg_dataset(n_samples, n_features, n_classes)
        st.success(f"Generated synthetic dataset with {len(data_df)} samples and {n_classes} classes")
    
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
            st.dataframe(data_df.head(), use_container_width=True)
        with col_b:
            class_counts = summarize_class_distribution(data_df['label'])
            fig = px.bar(x=class_counts.index, y=class_counts.values, labels={'x': 'Emotion', 'y': 'Count'}, 
                        title="Class Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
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
        
        # Store in session state
        st.session_state.label_encoder = label_encoder
        st.session_state.class_names = class_names
        st.session_state.n_classes = n_classes
        st.session_state.detected_channels = detected_channels
        st.session_state.timesteps = timesteps
        st.session_state.scaler = scaler
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test
        
        st.info("Data preprocessing complete! Go to 'Model & Training' tab to build and train your model.")

# ======================================================================
# TAB 2: MODEL & TRAINING
# ======================================================================
elif app_tab == "Model & Training":
    st.header("Model & Training")
    
    if st.session_state.data_df is None:
        st.warning("Please load data in the 'Data & Preprocessing' tab first.")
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
        
        # Prepare input data
        st.write(f"Preparing {model_type} model...")
        
        if model_type.startswith("1D"):
            detected_channels = st.session_state.detected_channels
            timesteps = st.session_state.timesteps
            y_train = st.session_state.y_train
            y_test = st.session_state.y_test
            n_classes = st.session_state.n_classes
            
            # Reconstruct X arrays (would need to be saved; for now show message)
            st.info("Note: For proper model training, re-run the Data & Preprocessing tab with your desired settings.")
            
            st.write(f"Model input shape: ({timesteps}, {detected_channels})")
            input_shape = (timesteps, detected_channels)
            model = build_1d_cnn(input_shape, n_classes)
            st.write("Built 1D-CNN model")
            
        else:
            st.write("Model input shape: (64, 64, 1)")
            input_shape = (64, 64, 1)
            n_classes = st.session_state.n_classes
            model = build_simple_2d_cnn(input_shape, n_classes)
            st.write("Built 2D-CNN model")
        
        st.session_state.model = model
        
        # Training button
        if st.button("Train Model"):
            st.info("Starting training...")
            progress_text = st.empty()
            progress_bar = st.progress(0)
            
            class StreamlitProgressCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    self.epoch = epoch + 1
                    tot = epochs
                    pct = int((self.epoch / tot) * 100)
                    progress_bar.progress(min(pct, 100))
                    msg = f"Epoch {self.epoch}/{tot} - loss: {logs.get('loss'):.4f} - val_loss: {logs.get('val_loss', 0):.4f}"
                    progress_text.text(msg)
            
            callbacks = []
            if early_stop:
                callbacks.append(EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True))
            callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6))
            callbacks.append(StreamlitProgressCallback())
            
            # Dummy training (you would use actual X_train_input, y_train_cat)
            st.warning("Model training placeholder - implement with actual training data")
            st.success("Training complete (placeholder)")

# ======================================================================
# TAB 3: TESTING & EVALUATION
# ======================================================================
elif app_tab == "Testing & Evaluation":
    st.header("Testing & Evaluation")
    
    if st.session_state.model is None:
        st.warning("Please train a model in the 'Model & Training' tab first.")
    else:
        st.info("Model evaluation results would appear here.")

# ======================================================================
# TAB 4: VISUALIZATION & DIAGNOSTICS
# ======================================================================
elif app_tab == "Visualization & Diagnostics":
    st.header("Visualization & Diagnostics")
    
    if st.session_state.X_test_input is None:
        st.warning("Please complete training in the 'Model & Training' tab first.")
    else:
        st.info("Visualizations would appear here.")

# ======================================================================
# TAB 5: EXPORT RESULTS
# ======================================================================
elif app_tab == "Export Results":
    st.header("Export & Save")
    
    if st.session_state.model is not None:
        if st.button("Download Model (.h5)"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".h5")
            st.session_state.model.save(tmp.name)
            tmp.close()
            with open(tmp.name, 'rb') as f:
                st.download_button("Click to download", f, file_name="eeg_emotion_model.h5")
    else:
        st.info("Train a model first to export it.")

st.markdown("---")
st.caption("EEG Emotion Prediction Pipeline")
