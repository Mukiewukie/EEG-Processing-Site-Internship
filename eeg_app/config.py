"""Application labels and initial session state."""

PAGE_NAMES = (
    "Data & preprocessing",
    "Model training",
    "Evaluation",
    "Diagnostics",
    "Export",
)

DEFAULT_STATE = {
    "data_df": None,
    "data_source": None,
    "data_fingerprint": None,
    "prepared": None,
    "model": None,
    "history": None,
    "X_train_input": None,
    "X_test_input": None,
    "y_train": None,
    "y_test": None,
    "class_names": None,
    "n_classes": None,
    "detected_channels": None,
    "timesteps": None,
    "X_train_scaled": None,
    "X_test_scaled": None,
    "trained_model_type": None,
    "y_test_pred": None,
    "y_test_proba": None,
}
