# EEG Feature Analysis

A Streamlit application for preparing labeled, tabular feature data, training a
1D or 2D convolutional classifier, and inspecting held-out predictions. The
included synthetic dataset demonstrates the workflow; it is not measured EEG.

The application does not load raw EEG recordings or establish a channel
montage, sampling rate, or clinical interpretation. The FFT diagnostic assumes
250 Hz and should be treated as a feature-space diagnostic unless the input
columns are known to represent time samples at that rate.

## Functionality

- Load a CSV upload or HTTP(S) CSV URL, or generate a seeded synthetic table.
- Inspect numeric features and label counts.
- Create a stratified train/test split, then apply SMOTE, random undersampling,
  and optional noise, time-shift, and crop augmentation to training rows only.
- Train the original 1D CNN on reshaped feature sequences or the 2D CNN on
  channel-averaged spectrogram images.
- Review held-out classification metrics, confusion matrix, predictions,
  training curves, one-vs-rest ROC curves, and a t-SNE view.
- Download the Keras model, prediction table, and classification report.

## Processing pipeline

1. The `label` column is encoded with scikit-learn's `LabelEncoder`; other
   columns are converted to finite `float32` values in their original order.
2. A stratified split uses the configured test fraction and random seed.
3. SMOTE or random undersampling applies to the training partition only.
4. Optional augmentation applies Gaussian noise at `0.02`, a random shift up
   to `max(1, timesteps // 20)`, and a `0.95` crop followed by zero padding.
   It creates the configured number of variants for each training row.
5. `StandardScaler` is fit on prepared training rows and transforms both
   partitions.
6. The 1D model uses the original Conv1D layer sequence. The 2D model converts
   each flattened row into a normalized 64×64 spectrogram image, averaging
   channels first. Models use categorical cross-entropy and Adam.
7. A stratified 10% slice of the prepared training partition is used for
   validation and early stopping. The held-out test partition is used only for
   final predictions and evaluation.

The automatic channel heuristic checks 4, 8, 16, 32, then 64 channels, choosing
the first divisor that leaves at least 8 time steps; otherwise it uses one
channel. The row is reshaped in its original column order. This heuristic does
not infer physical EEG channel names or confirm the data's sampling rate.

The FFT band calculation keeps the original inclusive ranges: delta 0.5–4 Hz,
theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz, and gamma 30–100 Hz. It averages
FFT power across selected bins and channels, then divides each band's value by
the sum of band values.

## Architecture

```text
app.py                         Streamlit entry point
eeg_app/
  app.py                       Navigation and page routing
  config.py                    Page names and session defaults
  data/
    csv.py                     Input parsing and validation
    synthetic.py               Seeded synthetic feature rows
  services/
    preprocessing.py           Split, balance, augment, and scale
  processing/
    augmentation.py            Noise, time shift, and crop
    models.py                  1D and 2D CNN definitions
    spectral.py                FFT bands and spectrogram transforms
  analysis/metrics.py          One-vs-rest ROC calculations
  visualization/charts.py      Shared Plotly chart builders
  ui/layout.py                 Sidebar shell, styles, and session state
  ui/rendering.py              Plotly sizing across Streamlit versions
  pages/                       Data, training, evaluation, diagnostics, export
tests/                         Numerical regression and pipeline checks
checkpoints/pre-refactor-2026-12-26/
                               Original source snapshot and restore notes
```

The root `models.py` and `utils.py` files are compatibility shims for the
original import paths. New code should import from the `eeg_app` package.

## Setup and run

Python 3.11 or newer is required. From the project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints the local address, normally `http://localhost:8501`.

## Tests

Run the numerical regression and data preparation checks with:

```bash
python -m unittest discover -s tests -v
```

The tests compare processing functions with the saved pre-refactor source on
deterministic inputs and verify that the held-out test partition is not
resampled or augmented.

## Find and change algorithms

- CNN layers and optimizer setup: `eeg_app/processing/models.py`
- FFT bands and spectrogram preparation: `eeg_app/processing/spectral.py`
- Noise, shifts, and crops: `eeg_app/processing/augmentation.py`
- Data splitting, balancing, and scaling: `eeg_app/services/preprocessing.py`
- Page-level controls: `eeg_app/pages/`

## Known limitations

- Inputs are tabular features; raw EDF/BDF acquisition and channel metadata are
  not implemented.
- The original workflow performed resampling and augmentation before its
  train/test split and used test rows as Keras validation data. Preparation now
  splits first, and training validation comes from training rows. Results may
  differ from the old workflow, but the test metrics no longer reuse those rows
  during resampling, augmentation, or early stopping.
- SMOTE retains its default `k_neighbors=5`, so a minority class needs at least
  six training rows. The UI reports this requirement when it is not met.
- The 2D model's image is made from a single averaged feature sequence; this is
  not a conventional per-channel EEG time-frequency map.
- The system Python on the original host has an incompatible TensorFlow build.
  Use the project virtual environment steps above; the training page checks
  TensorFlow in a child process so a broken native install cannot stop Streamlit.
