import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Tuple, Dict, Any, Optional, List
from sklearn.metrics import roc_curve, auc


def bytes_to_df(uploaded_file):
    uploaded_file.seek(0)
    content = uploaded_file.read()
    for enc in ('utf-8', 'latin-1'):
        try:
            s = content.decode(enc)
            break
        except Exception:
            s = None
    if s is None:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    sep = ','
    if '\t' in s and s.count('\t') > s.count(','):
        sep = '\t'
    uploaded_file.seek(0)
    return pd.read_csv(io.StringIO(s), sep=sep)


def ensure_label_column(df):
    return 'label' in df.columns


def summarize_class_distribution(labels):
    return labels.value_counts()


def plot_confusion_matrix(cm, labels):
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=labels, y=labels, colorscale='Blues',
        hovertemplate='True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
    ))
    fig.update_layout(title='Confusion Matrix', xaxis_title='Predicted', yaxis_title='True', height=600)
    return fig


def classification_report_df(report):
    df = pd.DataFrame(report).T
    keep_cols = [c for c in df.columns if c in ['precision', 'recall', 'f1-score', 'support']]
    return df[keep_cols]


def plot_training_history(history):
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
        title='Training History', xaxis_title='Epoch',
        yaxis=dict(title='Accuracy'),
        yaxis2=dict(title='Loss', overlaying='y', side='right'),
        height=500
    )
    return fig


def plot_tsne(emb, labels, class_names):
    df = pd.DataFrame({'x': emb[:, 0], 'y': emb[:, 1], 'label': labels})
    fig = px.scatter(df, x='x', y='y', color='label', title='t-SNE Embedding', labels={'label': 'Emotion'})
    return fig


def compute_roc_multi(y_true, y_score, n_classes):
    fpr = dict(); tpr = dict(); roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    return fpr, tpr, roc_auc


def generate_synthetic_eeg_dataset(n_samples, n_features, n_classes):
    X, y = [], []
    for c in range(n_classes):
        center = np.random.uniform(-1, 1, size=n_features)
        count = n_samples // n_classes
        for _ in range(count):
            sample = center + np.random.normal(scale=0.5, size=n_features)
            X.append(sample)
            y.append(f"emotion_{c}")
    X = np.vstack(X)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
    df['label'] = y
    return df