"""Consistent, restrained Plotly charts for model results."""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


CHART_LAYOUT = {
    "template": "plotly_white",
    "font": {"family": "Arial, sans-serif", "color": "#24313A", "size": 13},
    "paper_bgcolor": "#FFFFFF",
    "plot_bgcolor": "#FFFFFF",
    "margin": {"l": 42, "r": 24, "t": 48, "b": 42},
    "colorway": ["#315D70", "#9A6B32", "#4B7E68", "#765D8C", "#A04D4D"],
}


def plot_class_distribution(class_counts: pd.Series) -> go.Figure:
    figure = px.bar(
        x=class_counts.index.astype(str),
        y=class_counts.values,
        labels={"x": "Class label", "y": "Rows"},
    )
    figure.update_layout(**CHART_LAYOUT, showlegend=False, height=300)
    figure.update_traces(marker_color="#315D70")
    return figure


def plot_confusion_matrix(matrix, labels) -> go.Figure:
    figure = go.Figure(data=go.Heatmap(
        z=matrix,
        x=labels,
        y=labels,
        colorscale=[[0, "#F2F5F6"], [1, "#315D70"]],
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        colorbar={"title": "Rows"},
    ))
    figure.update_layout(
        **CHART_LAYOUT,
        xaxis_title="Predicted class",
        yaxis_title="True class",
        height=430,
    )
    return figure


def classification_report_df(report) -> pd.DataFrame:
    frame = pd.DataFrame(report).T
    keep_columns = [
        column for column in frame.columns
        if column in ["precision", "recall", "f1-score", "support"]
    ]
    return frame[keep_columns]


def plot_training_history(history) -> go.Figure:
    figure = go.Figure()
    values = history.history
    if "accuracy" in values:
        figure.add_trace(go.Scatter(y=values["accuracy"], name="Training accuracy"))
    if "val_accuracy" in values:
        figure.add_trace(go.Scatter(y=values["val_accuracy"], name="Validation accuracy"))
    if "loss" in values:
        figure.add_trace(go.Scatter(y=values["loss"], name="Training loss", yaxis="y2"))
    if "val_loss" in values:
        figure.add_trace(go.Scatter(y=values["val_loss"], name="Validation loss", yaxis="y2"))
    figure.update_layout(
        **CHART_LAYOUT,
        xaxis_title="Epoch",
        yaxis={"title": "Accuracy", "rangemode": "tozero"},
        yaxis2={"title": "Loss", "overlaying": "y", "side": "right"},
        height=380,
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return figure


def plot_tsne(embedding, labels) -> go.Figure:
    frame = pd.DataFrame({"x": embedding[:, 0], "y": embedding[:, 1], "label": labels})
    figure = px.scatter(frame, x="x", y="y", color="label", labels={"label": "Class"})
    figure.update_layout(**CHART_LAYOUT, height=430, legend_title_text="Class")
    figure.update_traces(marker={"size": 8, "opacity": 0.82})
    return figure


def plot_roc(false_positive_rate, true_positive_rate, area, class_names) -> go.Figure:
    figure = go.Figure()
    for class_index, class_name in enumerate(class_names):
        figure.add_trace(go.Scatter(
            x=false_positive_rate[class_index],
            y=true_positive_rate[class_index],
            mode="lines",
            name="{} (AUC {:.2f})".format(class_name, area[class_index]),
        ))
    figure.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash"}
    ))
    figure.update_layout(
        **CHART_LAYOUT,
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        height=400,
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return figure
