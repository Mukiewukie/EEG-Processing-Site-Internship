# app.py
"""
EEG Emotion Prediction App (single-file)
----------------------------------------
Complete pipeline:
1) Balanced Data Preparation (SMOTE / undersampling / none / augmentation)
2) Stratified 80/20 split
3) CNN training (on raw features or spectrogram images)
4) Test-time evaluation + per-class metrics
5) Visualizations: confusion matrix, classification report, band powers, spectrograms, t-SNE, ROC, training history

Notes:
- Single-file Streamlit app for local/Codespace usage.
- For large uploads, adjust server.maxUploadSize at top.
"""

import os
import io
import math
import time
import tempfile
import base64
import warnings
from typing import Tuple, Dict, Any, Optional, List

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import mlab

# sklearn / imblearn / tensorflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, roc_curve, auc
)
from sklearn.manifold import TSNE
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Conv2D, Conv1D, MaxPooling2D, MaxPooling1D, Flatten,
    GlobalAveragePooling1D, GlobalAveragePooling2D, Dropout, BatchNormalization,
    Input, Reshape
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# Increase upload limit locally (MB)

# Silence warnings for cleaner output
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# ------------------------------
# Utility helper functions
# ------------------------------
def bytes_to_df(uploaded_file: io.BytesIO) -> pd.DataFrame:
    """Read CSV bytes into DataFrame; robust to separators."""
    uploaded_file.seek(0)
    content = uploaded_file.read()
    # Try common encodings
    for enc in ('utf-8', 'latin-1'):
        try:
            s = content.decode(enc)
            break
        except Exception:
            s = None
    if s is None:
        # fallback: use pandas direct
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    # attempt to infer separator
    sep = ','
    if '\t' in s and s.count('\t') > s.count(','):
        sep = '\t'
    uploaded_file.seek(0)
    return pd.read_csv(io.StringIO(s), sep=sep)

def ensure_label_column(df: pd.DataFrame) -> bool:
    return 'label' in df.columns

def summarize_class_distribution(labels: pd.Series) -> pd.Series:
    return labels.value_counts()

def download_link(obj, filename: str, text: str):
    """Create a download link for DataFrame or bytes."""
    if isinstance(obj, pd.DataFrame):
        csv = obj.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
        return href
    elif isinstance(obj, (bytes, bytearray)):
        b64 = base64.b64encode(obj).decode()
        href = f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}">{text}</a>'
        return href
    else:
        return None

# ------------------------------
# Signal Analysis helpers
# ------------------------------
def band_power_from_fft(sig: np.ndarray, fs: int = 250) -> Dict[str, float]:
    """
    Compute average band power across channels using the FFT-based PSD.
    sig: array (n_samples, n_channels)
    """
    if sig.ndim == 1:
        sig = sig[:, None]
    n = sig.shape[0]
    # Use welch-like power estimate via FFT (simple)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig, axis=0)) ** 2) / n
    bands = {
        'Delta (0.5-4Hz)': (0.5, 4),
        'Theta (4-8Hz)': (4, 8),
        'Alpha (8-13Hz)': (8, 13),
        'Beta (13-30Hz)': (13, 30),
        'Gamma (30-100Hz)': (30, 100)
    }
    band_powers = {}
    total = 0.0
    for name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        power = psd[idx, :].mean()  # average across freqs and channels
        band_powers[name] = float(power)
        total += power
    # Normalize
    if total > 0:
        for k in band_powers:
            band_powers[k] = band_powers[k] / total
    return band_powers

def compute_spectrogram(sig: np.ndarray, fs: int = 250, nperseg: int = 256, noverlap: int = 128):
    """
    Compute spectrogram using matplotlib.mlab.specgram for a single channel
    or average across channels.
    Returns freqs, times, Sxx (power).
    """
    if sig.ndim == 2 and sig.shape[1] > 1:
        # compute spectrogram per channel and average
        S_list = []
        for ch in range(sig.shape[1]):
            S, freqs, t = mlab.specgram(sig[:, ch], NFFT=nperseg, Fs=fs, noverlap=noverlap)
            S_list.append(S)
        Sxx = np.mean(np.stack(S_list, axis=0), axis=0)
        return freqs, t, Sxx
    else:
        chsig = sig.flatten()
        Sxx, freqs, t = mlab.specgram(chsig, NFFT=nperseg, Fs=fs, noverlap=noverlap)
        return freqs, t, Sxx

# ------------------------------
# Data augmentation helpers
# ------------------------------
def add_gaussian_noise(X: np.ndarray, noise_level: float = 0.01) -> np.ndarray:
    noise = np.random.normal(0, noise_level * np.std(X, axis=0, keepdims=True), X.shape)
    return X + noise

def time_shift(X: np.ndarray, shift_max: int = 50) -> np.ndarray:
    """Randomly shift each sample along time axis by up to shift_max samples."""
    if X.ndim == 3:
        # (samples, timesteps, channels)
        X_aug = np.zeros_like(X)
        for i in range(X.shape[0]):
            shift = np.random.randint(-shift_max, shift_max + 1)
            if shift > 0:
                X_aug[i, shift:, :] = X[i, :-shift, :]
            elif shift < 0:
                X_aug[i, :shift, :] = X[i, -shift:, :]
            else:
                X_aug[i] = X[i]
        return X_aug
    else:
        # fallback: return original
        return X

def random_crop(X: np.ndarray, crop_frac: float = 0.9) -> np.ndarray:
    """Randomly crop time-series samples to crop_frac of original length and pad back."""
    if X.ndim != 3:
        return X
    n_samples, T, C = X.shape
    newT = int(T * crop_frac)
    X_out = np.zeros_like(X)
    for i in range(n_samples):
        start = np.random.randint(0, T - newT + 1)
        cropped = X[i, start:start + newT, :]
        # pad to original length centered
        pad_before = (T - newT) // 2
        pad_after = T - newT - pad_before
        X_out[i] = np.pad(cropped, ((pad_before, pad_after), (0, 0)), mode='constant')
    return X_out

# ------------------------------
# CNN model builders
# ------------------------------
def build_1d_cnn(input_shape: Tuple[int, int], n_classes: int) -> tf.keras.Model:
    """
    Build a Conv1D-based model for raw multi-channel time-series input:
    input_shape: (timesteps, channels)
    """
    model = Sequential([
        Input(shape=input_shape),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(2),
        Dropout(0.2),

        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        MaxPooling1D(2),
        Dropout(0.3),

        Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling1D(),

        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def build_simple_2d_cnn(input_shape: Tuple[int, int, int], n_classes: int) -> tf.keras.Model:
    """Build a simple 2D CNN for spectrogram images (freq x time x channels=1)"""
    model = Sequential([
        Input(shape=input_shape),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        GlobalAveragePooling2D(),

        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ------------------------------
# Evaluation & plotting helpers
# ------------------------------
def plot_confusion_matrix(cm: np.ndarray, labels: List[str]) -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        hovertemplate='True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
    ))
    fig.update_layout(title='Confusion Matrix', xaxis_title='Predicted', yaxis_title='True', height=600)
    return fig

def classification_report_df(report: Dict[str, Any]) -> pd.DataFrame:
    """Convert sklearn classification_report (output_dict=True) to DataFrame."""
    df = pd.DataFrame(report).T
    # keep precision, recall, f1-score, support
    keep_cols = [c for c in df.columns if c in ['precision', 'recall', 'f1-score', 'support']]
    return df[keep_cols]

def plot_training_history(history: tf.keras.callbacks.History) -> go.Figure:
    fig = go.Figure()
    if 'accuracy' in history.history:
        fig.add_trace(go.Scatter(y=history.history['accuracy'], name='Train Acc'))
    if 'val_accuracy' in history.history:
        fig.add_trace(go.Scatter(y=history.history['val_accuracy'], name='Val Acc'))
    if 'loss' in history.history:
        fig.add_trace(go.Scatter(y=history.history['loss'], name='Train Loss', yaxis='y2'))
    if 'val_loss' in history.history:
        fig.add_trace(go.Scatter(y=history.history['val_loss'], name='Val Loss', yaxis='y2'))
    fig.update_layout(
        title='Training History',
        xaxis_title='Epoch',
        yaxis=dict(title='Accuracy'),
        yaxis2=dict(title='Loss', overlaying='y', side='right'),
        height=500
    )
    return fig

def plot_tsne(emb: np.ndarray, labels: np.ndarray, class_names: List[str]) -> go.Figure:
    df = pd.DataFrame({'x': emb[:, 0], 'y': emb[:, 1], 'label': labels})
    fig = px.scatter(df, x='x', y='y', color='label', title='t-SNE Embedding', labels={'label': 'Emotion'})
    return fig

def compute_roc_multi(y_true: np.ndarray, y_score: np.ndarray, n_classes: int):
    """Compute ROC curve and AUC for each class (one-vs-rest)"""
    fpr = dict(); tpr = dict(); roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    return fpr, tpr, roc_auc

# ------------------------------
# UI: Fabulous header and layout
# ------------------------------
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        color: white;
        padding: 18px;
        border-radius: 12px;
        text-align: center;
    }
    .muted {
        color: #ddd;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-header'><h1>🎭 EEG Emotion Prediction — Full Pipeline</h1><div class='muted'>Balanced data → stratified split → CNN training → evaluation & visualizations</div></div>", unsafe_allow_html=True)
st.write("")

# Sidebar controls
st.sidebar.header("1) Data & Preprocessing")
upload_choice = st.sidebar.radio("Data source", ["Upload CSV", "Use sample dataset (synthetic)", "Load from URL"])

uploaded_file = None
data_df = None

if upload_choice == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV (rows=samples, label column named 'label')", type=["csv"])
elif upload_choice == "Load from URL":
    csv_url = st.sidebar.text_input("CSV raw URL (GitHub/GDrive public link)")
    if csv_url:
        try:
            data_df = pd.read_csv(csv_url)
            st.sidebar.success(f"Loaded {len(data_df)} rows from URL")
        except Exception as e:
            st.sidebar.error(f"Failed to load URL: {e}")
else:
    # synthetic dataset generator choices
    n_samples = st.sidebar.slider("Synthetic samples", 100, 5000, 800)
    n_features = st.sidebar.selectbox("Feature count (channels*time flattened)", [32, 64, 128, 256])
    n_classes = st.sidebar.selectbox("Number of emotions", [2, 3, 4, 5], index=2)

# Preprocessing options
use_augmentation = st.sidebar.checkbox("Apply data augmentation (time-shift + noise)", value=True)
augment_times = st.sidebar.number_input("Augment times per minority sample", min_value=1, max_value=10, value=2)
balance_method = st.sidebar.selectbox("Balancing method", ["smote", "undersample", "none"])
split_test_size = st.sidebar.slider("Test size (fraction)", 0.1, 0.4, 0.2, 0.05)

st.sidebar.markdown("---")
st.sidebar.header("2) Model & Training")
model_type = st.sidebar.selectbox("Model type", ["1D-CNN (raw signals)", "2D-CNN (spectrogram)"])
epochs = st.sidebar.slider("Epochs", 5, 200, 30)
batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32, 64], index=2)
early_stop = st.sidebar.checkbox("Early stopping", value=True)
patience = st.sidebar.number_input("Early stop patience", min_value=2, max_value=30, value=8)
learning_rate = st.sidebar.number_input("Learning rate", value=0.001, format="%.5f")
st.sidebar.markdown("---")
st.sidebar.header("3) Misc")
random_seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=42)
st.sidebar.caption("Use URL if your CSV is larger than your environment upload limit (e.g., Codespaces).")

# ------------------------------
# Load / Build dataset
# ------------------------------
np.random.seed(int(random_seed))
tf.random.set_seed(int(random_seed))

if uploaded_file is not None:
    # Read uploaded CSV
    try:
        data_df = bytes_to_df(uploaded_file)
        st.success(f"Uploaded {uploaded_file.name} ({len(data_df)} rows)")
    except Exception as e:
        st.error(f"Could not read uploaded CSV: {e}")
        st.stop()
elif upload_choice == "Use sample dataset (synthetic)":
    # create synthetic EEG-like dataset
    # We'll build: each sample = flattened concatenation of channels*time. We'll simulate 8 channels x L timesteps, but store flattened features.
    # For demo purposes we create features and labels.
    def generate_synthetic_eeg_dataset(n_samples: int, n_features: int, n_classes: int) -> pd.DataFrame:
        # create clusters for each class
        X = []
        y = []
        for c in range(n_classes):
            center = np.random.uniform(-1, 1, size=n_features)
            # generate n_samples/n_classes points around center
            count = n_samples // n_classes
            for _ in range(count):
                sample = center + np.random.normal(scale=0.5, size=n_features)
                X.append(sample)
                y.append(f"emotion_{c}")
        X = np.vstack(X)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
        df['label'] = y
        return df
    n_classes = int(n_classes)
    data_df = generate_synthetic_eeg_dataset(n_samples, n_features, n_classes)
    st.success(f"Generated synthetic dataset with {len(data_df)} samples and {n_classes} classes")

if data_df is None:
    st.info("Upload a CSV, choose sample dataset, or provide a CSV URL to begin.")
    st.stop()

# Ensure label column exists
if not ensure_label_column(data_df):
    st.error("Your dataset must contain a 'label' column. Please add one and re-upload.")
    st.stop()

# Quick preview & class distribution
st.subheader("Data Preview & Class Distribution")
col_a, col_b = st.columns([2, 1])
with col_a:
    st.dataframe(data_df.head(), use_container_width=True)
with col_b:
    class_counts = summarize_class_distribution(data_df['label'])
    fig = px.bar(x=class_counts.index, y=class_counts.values, labels={'x': 'Emotion', 'y': 'Count'}, title="Class Distribution")
    st.plotly_chart(fig, use_container_width=True)
    st.write(class_counts.to_frame("count"))

# ------------------------------
# Balanced Data Preparation
# ------------------------------
st.markdown("## 1) Balanced Data Preparation")

labels = data_df['label'].copy()
features_df = data_df.drop(columns=['label']).copy()
st.write(f"Feature matrix shape: {features_df.shape}")

# Encode labels now (but keep mapping)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(labels)
class_names = list(label_encoder.classes_)
n_classes = len(class_names)
st.write(f"Detected {n_classes} classes: {class_names}")

# If features are flattened time-series, we may need to reshape for 1D CNN:
# We attempt to detect if features correspond to (timesteps x channels)
# Heuristic: if number of features is divisible by common channel counts (4,8,16,32)
n_features = features_df.shape[1]
possible_channels = [4, 8, 16, 32, 64]
detected_channels = None
for c in possible_channels:
    if n_features % c == 0 and n_features // c >= 8:
        detected_channels = c
        break
if detected_channels is None:
    # fallback: 1 channel time-series of length n_features
    detected_channels = 1
timesteps = n_features // detected_channels

st.write(f"Auto-detected channels: {detected_channels}, timesteps: {timesteps} (reshaping strategy)")

# Convert to numpy arrays
X = features_df.values.astype(np.float32)
y = y_encoded

# Optionally convert to 3D shape for 1D CNN (samples, timesteps, channels)
if model_type.startswith("1D"):
    if detected_channels == 1:
        X_reshaped = X.reshape((X.shape[0], timesteps, 1))
    else:
        X_reshaped = X.reshape((X.shape[0], timesteps, detected_channels))
    st.write(f"Reshaped X to {X_reshaped.shape} for 1D CNN")
else:
    # for spectrogram-based 2D CNN, we'll later compute spectrogram images per sample
    X_reshaped = None

# Check for imbalance and show ratio
counts = np.bincount(y)
max_count = counts.max()
min_count = counts.min()
imbalance_ratio = float(max_count / (min_count + 1e-8))
st.write(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}")

# Apply balancing
st.markdown("### Balancing Options")
st.write("Selected method:", balance_method)
if balance_method == "smote":
    st.write("Applying SMOTE (oversampling minority classes)...")
    # SMOTE requires 2D feature matrix (samples x features)
    smote = SMOTE(random_state=int(random_seed))
    X_bal, y_bal = smote.fit_resample(X, y)
    st.write("After SMOTE:", pd.Series(y_bal).value_counts().to_dict())
elif balance_method == "undersample":
    st.write("Applying Random Undersampling (reduce majority classes)...")
    rus = RandomUnderSampler(random_state=int(random_seed))
    X_bal, y_bal = rus.fit_resample(X, y)
    st.write("After undersampling:", pd.Series(y_bal).value_counts().to_dict())
else:
    st.write("No balancing applied.")
    X_bal, y_bal = X, y

# Optional augmentation applied after balancing to minority classes
if use_augmentation:
    st.markdown("### Data Augmentation")
    st.write(f"Augmenting minority classes {augment_times} times each using simple transforms (noise, time-shift, cropping) - applied only for 1D model")
    if model_type.startswith("1D"):
        # reshape features into 3d for augmentation if needed
        if detected_channels == 1:
            X3 = X_bal.reshape((X_bal.shape[0], timesteps, 1))
        else:
            X3 = X_bal.reshape((X_bal.shape[0], timesteps, detected_channels))
        # compute per-class indices
        df_bal = pd.DataFrame({'label': y_bal})
        augmented_samples = []
        augmented_labels = []
        for cls in np.unique(y_bal):
            idx = np.where(y_bal == cls)[0]
            # if small class, make augmentations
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
            # combine
            X3_new = np.concatenate([X3, X_aug], axis=0)
            y_bal = np.concatenate([y_bal, np.array(augmented_labels)], axis=0)
            # flatten back to 2D for consistency if needed later
            X_bal = X3_new.reshape((X3_new.shape[0], -1))
            st.write(f"Added {len(augmented_samples)} augmented samples")
    else:
        st.write("Augmentation for 2D spectrogram path is currently not enabled (could add image transforms).")

# show post-balancing distribution
st.subheader("Post-processing Distribution")
st.write(pd.Series(y_bal).value_counts().sort_index().to_frame('count'))

# ------------------------------
# Dataset Split 80/20 (stratified)
# ------------------------------
st.markdown("## 2) Dataset Splitting (Stratified 80/20)")
test_size = float(split_test_size)
X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=test_size, random_state=int(random_seed), stratify=y_bal
)
st.write(f"Train samples: {len(X_train)} — Test samples: {len(X_test)}")

# Scale features (fit on train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# If building 1D model, reshape to 3D
if model_type.startswith("1D"):
    if detected_channels == 1:
        X_train_input = X_train_scaled.reshape((X_train_scaled.shape[0], timesteps, 1))
        X_test_input = X_test_scaled.reshape((X_test_scaled.shape[0], timesteps, 1))
    else:
        X_train_input = X_train_scaled.reshape((X_train_scaled.shape[0], timesteps, detected_channels))
        X_test_input = X_test_scaled.reshape((X_test_scaled.shape[0], timesteps, detected_channels))
    n_classes = len(np.unique(y_train))
    y_train_cat = to_categorical(y_train, num_classes=n_classes)
    y_test_cat = to_categorical(y_test, num_classes=n_classes)
else:
    # Compute spectrogram per sample and produce image tensors (single-channel)
    # We'll create fixed-size spectrogram images by using mlab.specgram and resizing.
    def compute_spectrogram_for_samples(X_2d, channels: int, timesteps: int, target_shape=(64, 64)):
        # X_2d: (N, features)
        imgs = []
        for i in range(X_2d.shape[0]):
            arr = X_2d[i].reshape((timesteps, channels)) if channels > 1 else X_2d[i].reshape((timesteps,))
            if channels > 1:
                arr = arr  # for now average channels inside compute_spectrogram
                freqs, t, S = compute_spectrogram(arr, fs=250)
            else:
                freqs, t, S = compute_spectrogram(arr, fs=250)
            # Normalize and resize S to target
            S_log = np.log1p(S)
            # simple resize via numpy (crop/pad) to target_shape
            S_resized = resize_image_to(S_log, target_shape)
            imgs.append(S_resized)
        imgs = np.array(imgs)[..., np.newaxis]  # add channel axis
        return imgs

    # Simple image resize (nearest / pad)
    def resize_image_to(img: np.ndarray, target_shape: Tuple[int, int]):
        h, w = img.shape
        th, tw = target_shape
        # center-crop or pad
        out = np.zeros((th, tw))
        # scale if larger
        if h >= th and w >= tw:
            # crop center
            start_h = (h - th) // 2
            start_w = (w - tw) // 2
            out = img[start_h:start_h + th, start_w:start_w + tw]
        else:
            # pad into center
            start_h = max((th - h) // 2, 0)
            start_w = max((tw - w) // 2, 0)
            out[start_h:start_h + h, start_w:start_w + w] = img[:th, :tw]
        # normalize
        if np.max(out) > 0:
            out = out / np.max(out)
        return out

    st.write("Computing spectrogram images for 2D-CNN (this may take a while)...")
    X_train_input = compute_spectrogram_for_samples(X_train_scaled, detected_channels, timesteps, target_shape=(64, 64))
    X_test_input = compute_spectrogram_for_samples(X_test_scaled, detected_channels, timesteps, target_shape=(64, 64))
    n_classes = len(np.unique(y_train))
    y_train_cat = to_categorical(y_train, num_classes=n_classes)
    y_test_cat = to_categorical(y_test, num_classes=n_classes)
    st.write("Spectrogram shapes:", X_train_input.shape, X_test_input.shape)

# ------------------------------
# Model Building
# ------------------------------
st.markdown("## 3) Model Building & Training")

if model_type.startswith("1D"):
    input_shape = X_train_input.shape[1:]  # (timesteps, channels)
    model = build_1d_cnn(input_shape, n_classes)
    st.write("Built 1D-CNN:", model.summary())
else:
    input_shape = X_train_input.shape[1:]  # (H, W, 1)
    model = build_simple_2d_cnn(input_shape, n_classes)
    st.write("Built 2D-CNN:", model.summary())

# Callbacks
callbacks = []
if early_stop:
    callbacks.append(EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True))
callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6))

# Training UI
train_button = st.button("Train Model")
if train_button:
    st.info("Starting training... (this may take some time, progress will be shown)")
    progress_text = st.empty()
    progress_bar = st.progress(0)

    class StreamlitProgressCallback(tf.keras.callbacks.Callback):
        def __init__(self, prog_bar, text_holder):
            super().__init__()
            self.prog_bar = prog_bar
            self.text_holder = text_holder
            self.epoch = 0

        def on_epoch_end(self, epoch, logs=None):
            self.epoch = epoch + 1
            tot = epochs
            pct = int((self.epoch / tot) * 100)
            self.prog_bar.progress(min(pct, 100))
            msg = f"Epoch {self.epoch}/{tot} — loss: {logs.get('loss'):.4f} — val_loss: {logs.get('val_loss', 0):.4f} — val_acc: {logs.get('val_accuracy', 0):.4f}"
            self.text_holder.text(msg)

    callbacks_with_prog = callbacks + [StreamlitProgressCallback(progress_bar, progress_text)]
    history = model.fit(
        X_train_input, y_train_cat,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_with_prog,
        verbose=0
    )
    st.success("Training finished")
    # training plots
    fig_hist = plot_training_history(history)
    st.plotly_chart(fig_hist, use_container_width=True)

    # Save model to temp file for download
    tmp_model_path = os.path.join(tempfile.gettempdir(), "eeg_emotion_model.h5")
    model.save(tmp_model_path)
    with open(tmp_model_path, "rb") as f:
        btn = st.download_button(
            label="Download trained model (.h5)",
            data=f,
            file_name="eeg_emotion_model.h5",
            mime="application/octet-stream"
        )

# ------------------------------
# Evaluation on Test Set
# ------------------------------
st.markdown("## 4) Testing & Evaluation (Held-out 20%)")

if 'history' in locals() or st.checkbox("Evaluate using model (maybe previously trained)?", False):
    # predict on test
    y_pred_proba = model.predict(X_test_input, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.array(y_test)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    st.write(f"Test Accuracy: **{acc*100:.2f}%** — Precision: {prec:.3f} — Recall: {rec:.3f} — F1-weighted: {f1:.3f}")

    # Classification report
    report = classification_report(y_true, y_pred, target_names=label_encoder.inverse_transform(np.arange(n_classes)), output_dict=True)
    report_df = classification_report_df(report)
    st.subheader("Classification Report (per-class)")
    st.dataframe(report_df.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}), use_container_width=True)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    st.subheader("Confusion Matrix")
    cm_fig = plot_confusion_matrix(cm, list(label_encoder.inverse_transform(np.arange(n_classes))))
    st.plotly_chart(cm_fig, use_container_width=True)

    # Per-class bar chart of F1
    per_class = []
    for cls_idx in range(n_classes):
        cls_name = label_encoder.inverse_transform([cls_idx])[0]
        stats = report.get(cls_name, {})
        per_class.append({
            'emotion': cls_name,
            'precision': stats.get('precision', 0),
            'recall': stats.get('recall', 0),
            'f1': stats.get('f1-score', 0),
            'support': stats.get('support', 0)
        })
    per_df = pd.DataFrame(per_class)
    fig_f1 = px.bar(per_df, x='emotion', y='f1', title='Per-class F1 Score', text=per_df['f1'].round(3))
    st.plotly_chart(fig_f1, use_container_width=True)

    # t-SNE visualization of test set embeddings (use model's penultimate layer if available else raw features)
    st.subheader("t-SNE visualization (test set)")
    try:
        # attempt to get embeddings from a layer before final Dense
        embedding_model = tf.keras.Model(inputs=model.input, outputs=model.layers[-3].output)  # best-effort
        embeddings = embedding_model.predict(X_test_input, verbose=0)
    except Exception:
        embeddings = X_test_input.reshape((X_test_input.shape[0], -1))
    tsne = TSNE(n_components=2, perplexity=30, random_state=int(random_seed))
    emb_2d = tsne.fit_transform(embeddings[:min(1000, embeddings.shape[0])])
    labels_sample = y_true[:min(1000, y_true.shape[0])]
    tsne_fig = plot_tsne(emb_2d, label_encoder.inverse_transform(labels_sample), class_names)
    st.plotly_chart(tsne_fig, use_container_width=True)

    # ROC curves (one-vs-rest)
    st.subheader("ROC Curves (one-vs-rest)")
    try:
        y_test_multi = to_categorical(y_true, num_classes=n_classes)
        fpr, tpr, roc_auc = compute_roc_multi(y_test_multi, y_pred_proba, n_classes)
        fig = go.Figure()
        for i in range(n_classes):
            fig.add_trace(go.Scatter(x=fpr[i], y=tpr[i],
                                     mode='lines',
                                     name=f'{label_encoder.inverse_transform([i])[0]} (AUC={roc_auc[i]:.2f})'))
        fig.update_layout(title='ROC Curves', xaxis_title='False Positive Rate', yaxis_title='True Positive Rate', height=600)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.write("Could not compute ROC curves:", e)

# ------------------------------
# 5) Visualize individual sample spectrogram + band powers
# ------------------------------
st.markdown("## 5) Sample-level Visualization & Diagnostic Tools")
sample_idx = st.number_input("Select sample index for detailed view (test set indices)", min_value=0, max_value=max(0, X_test_input.shape[0]-1), value=0)
if model_type.startswith("1D"):
    # reconstruct original signal shape for the selected sample
    sample = X_test_input[sample_idx]
    # if channels >1, plot first few channels
    fig = go.Figure()
    if sample.ndim == 2:
        for ch in range(min(sample.shape[1], 6)):
            fig.add_trace(go.Scatter(y=sample[:, ch], name=f'Ch{ch+1}'))
    else:
        fig.add_trace(go.Scatter(y=sample.flatten(), name='Signal'))
    fig.update_layout(title=f"Time-series for sample {sample_idx}", height=400)
    st.plotly_chart(fig, use_container_width=True)
    # band powers
    # recover to 2D array (timesteps, channels)
    if sample.ndim == 2:
        sig2d = sample
    else:
        sig2d = sample.reshape(-1, 1)
    band_pows = band_power_from_fft(sig2d, fs=250)
    bp_fig = px.bar(x=list(band_pows.keys()), y=list(band_pows.values()), title="Normalized Band Power")
    st.plotly_chart(bp_fig, use_container_width=True)

    # model prediction probabilities for the sample
    if 'model' in locals():
        probs = model.predict(np.expand_dims(sample, axis=0), verbose=0)[0]
        prob_df = pd.DataFrame({'emotion': label_encoder.inverse_transform(np.arange(n_classes)), 'prob': probs})
        prob_fig = px.bar(prob_df, x='emotion', y='prob', title=f"Model probabilities for sample {sample_idx}")
        st.plotly_chart(prob_fig, use_container_width=True)

else:
    # spectrogram image
    img = X_test_input[sample_idx, :, :, 0]
    st.image(img, width=600, caption=f"Spectrogram for sample {sample_idx} (normalized)")

# ------------------------------
# Export results & model
# ------------------------------
st.markdown("## Export / Save")
if 'model' in locals():
    # save model as bytes for download
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".h5")
    model.save(tmp.name)
    tmp.close()
    with open(tmp.name, 'rb') as f:
        st.download_button("Download model (.h5)", f, file_name="eeg_emotion_model.h5")
    # cleanup will be handled by OS or user

# Option to download processed dataset
if st.button("Download processed training dataset (CSV)"):
    df_out = pd.DataFrame(X_train_scaled)
    df_out['label'] = y_train
    csv_bytes = df_out.to_csv(index=False).encode('utf-8')
    st.download_button("Click to download CSV", csv_bytes, file_name="processed_train.csv", mime="text/csv")

st.markdown("---")
st.info("Pipeline complete. Use the controls in the sidebar to re-run with different balancing / augmentation / model options. If you'd like, I can expand this file with extra analysis modules (explainability, Grad-CAM, cross-validation, more augmentation).")
