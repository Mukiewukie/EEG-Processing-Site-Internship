"""Input, dataset inspection, and preprocessing workflow."""

import pandas as pd
import streamlit as st

from eeg_app.data.csv import bytes_to_df, summarize_class_distribution
from eeg_app.data.synthetic import generate_synthetic_eeg_dataset
from eeg_app.services.preprocessing import prepare_dataset
from eeg_app.ui.rendering import show_chart
from eeg_app.visualization.charts import plot_class_distribution


def _load_source(source: str, random_seed: int):
    if source == "Synthetic demo":
        sample_count = st.sidebar.slider("Rows", 100, 5000, 800, step=100)
        feature_count = st.sidebar.selectbox("Features", [32, 64, 128, 256])
        class_count = st.sidebar.selectbox("Classes", [2, 3, 4, 5], index=2)
        data = generate_synthetic_eeg_dataset(
            sample_count, feature_count, class_count, random_seed=random_seed
        )
        st.info(
            "Synthetic feature values are generated for workflow demonstration. "
            "They are not measured EEG."
        )
        return data
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Choose a CSV file",
            type=["csv", "tsv"],
            help="Rows are samples; the label column must be named 'label'.",
        )
        if uploaded is None:
            return None
        return bytes_to_df(uploaded)
    url = st.text_input("CSV URL", placeholder="https://…/features.csv")
    if not url:
        return None
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError("Enter an HTTP or HTTPS CSV URL.")
    return pd.read_csv(url)


def render() -> None:
    st.header("Data & preprocessing")
    st.write("Load a labeled feature table, inspect its class balance, and prepare model inputs.")
    source = st.sidebar.selectbox("Data source", ["Synthetic demo", "Upload CSV", "CSV URL"])
    if st.session_state.data_source != source:
        st.session_state.data_source = source
        st.session_state.prepared = None
        st.session_state.model = None
        st.session_state.history = None
        st.session_state.X_train_input = None
        st.session_state.X_test_input = None
        st.session_state.y_test_pred = None
        st.session_state.y_test_proba = None
    st.sidebar.markdown("### Preparation")
    balance_method = st.sidebar.selectbox(
        "Class balancing", ["SMOTE", "Random undersampling", "None"]
    )
    use_augmentation = st.sidebar.checkbox("Augment training rows", value=True)
    augment_times = st.sidebar.number_input(
        "Augmented rows per training row", min_value=1, max_value=10, value=2
    )
    test_size = st.sidebar.slider("Held-out test fraction", 0.1, 0.4, 0.2, 0.05)
    random_seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=42)

    try:
        data = _load_source(source, int(random_seed))
    except Exception as exc:
        st.error("Could not load the data: {}".format(exc))
        return
    if data is None:
        st.info("Choose a source to inspect a dataset.")
        return

    fingerprint = (
        source,
        tuple(data.columns),
        data.shape,
        pd.util.hash_pandas_object(data, index=True).values.tobytes(),
    )
    if st.session_state.data_fingerprint != fingerprint:
        st.session_state.data_fingerprint = fingerprint
        st.session_state.prepared = None
        st.session_state.model = None
        st.session_state.history = None
        st.session_state.X_train_input = None
        st.session_state.X_test_input = None
        st.session_state.y_test_pred = None
        st.session_state.y_test_proba = None
    st.session_state.data_df = data
    counts = summarize_class_distribution(data["label"]) if "label" in data else None
    metrics = st.columns(3)
    metrics[0].metric("Rows", "{:,}".format(len(data)))
    metrics[1].metric("Features", str(max(0, len(data.columns) - 1)))
    metrics[2].metric("Classes", str(data["label"].nunique()) if "label" in data else "—")
    st.subheader("Input table")
    left, right = st.columns([1.55, 1])
    with left:
        st.dataframe(data.head(12), width="stretch", hide_index=True)
    with right:
        if counts is not None:
            show_chart(plot_class_distribution(counts))
    with st.expander("Expected format"):
        st.code("feature_1,feature_2,…,label\n0.12,-0.08,…,class_a")
        st.caption("Feature columns must be numeric and finite. Column order is retained.")

    if st.button("Prepare dataset", type="primary"):
        readable_balance = {
            "SMOTE": "smote",
            "Random undersampling": "undersample",
            "None": "none",
        }[balance_method]
        try:
            with st.spinner("Splitting and preparing training rows…"):
                prepared = prepare_dataset(
                    data,
                    test_size=float(test_size),
                    random_seed=int(random_seed),
                    balance_method=readable_balance,
                    use_augmentation=use_augmentation,
                    augment_times=int(augment_times),
                )
            st.session_state.prepared = prepared
            st.session_state.model = None
            st.session_state.history = None
            st.session_state.X_train_input = None
            st.session_state.X_test_input = None
            st.session_state.y_test_pred = None
            st.session_state.y_test_proba = None
            st.session_state.trained_model_type = None
            st.success("Prepared {} training rows and {} held-out rows.".format(
                len(prepared["y_train"]), len(prepared["y_test"])
            ))
        except Exception as exc:
            st.error("Could not prepare this dataset: {}".format(exc))
            return

    prepared = st.session_state.prepared
    if prepared is not None:
        st.caption(
            "Prepared with {} balancing · augmentation {} · test fraction {:.0%} · seed {}".format(
                prepared["balance_method"],
                "on" if prepared["augmentation_enabled"] else "off",
                prepared["test_size"],
                prepared["random_seed"],
            )
        )
        st.subheader("Prepared partitions")
        before, after, held_out = st.columns(3)
        before.metric("Training rows before balance", "{:,}".format(int(prepared["train_counts_before"].sum())))
        after.metric("Training rows after balance and augmentation", "{:,}".format(len(prepared["y_train"])))
        held_out.metric("Held-out rows", "{:,}".format(len(prepared["y_test"])))
        count_table = pd.DataFrame({
            "Class": prepared["class_names"],
            "Training before": prepared["train_counts_before"],
            "Training after": prepared["train_counts_after"],
            "Held out": prepared["test_counts"],
        })
        st.dataframe(count_table, width="stretch", hide_index=True)
        st.caption(
            "The held-out partition is split before balancing and augmentation; "
            "those operations apply to training rows only."
        )
