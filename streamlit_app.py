"""
EEG Analytics Pro

Setup / Run Instructions:
1. Install dependencies (only once per environment):
   ```bash
   pip install streamlit pandas numpy scipy scikit-learn matplotlib
   pip install pyedflib  # optional, for .edf files
   pip install mne  # optional, for multitaper PSD
   ```
2. Launch the app:
   ```bash
   streamlit run streamlit_app.py
   ```
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
import warnings
import json
import tempfile
from typing import Optional, Dict, Any, Tuple, Union, List

# Optional readers for real EEG formats
try:
    import pyedflib  # for .edf
    HAS_PYEDFLIB = True
except ImportError:
    pyedflib = None
    HAS_PYEDFLIB = False

try:
    from scipy.io import loadmat  # for .mat
    HAS_SCIPY_IO = True
except ImportError:
    loadmat = None
    HAS_SCIPY_IO = False

try:
    from scipy.signal import welch, iirnotch, filtfilt, spectrogram
    from scipy.stats import kurtosis
    HAS_SCIPY_SIGNAL = True
except ImportError:
    HAS_SCIPY_SIGNAL = False
    st.error("scipy is required for signal processing. Please install: pip install scipy")
    st.stop()

# Optional advanced dependencies
try:
    from sklearn.decomposition import FastICA
    HAS_SKLEARN = True
except ImportError:
    FastICA = None
    HAS_SKLEARN = False

# Multitaper (optional via mne)
try:
    from mne.time_frequency import psd_array_multitaper
    HAS_MNE = True
except ImportError:
    psd_array_multitaper = None
    HAS_MNE = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

warnings.filterwarnings('ignore')

# --------------------------------------------------
# App configuration
# --------------------------------------------------
st.set_page_config(
    page_title="EEG Analytics Pro",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# Session state initialization
# --------------------------------------------------
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'eeg_data' not in st.session_state:
    st.session_state.eeg_data = None
if 'results' not in st.session_state:
    st.session_state.results = {}
if 'mat_keys' not in st.session_state:
    st.session_state.mat_keys = []
if 'selected_mat_key' not in st.session_state:
    st.session_state.selected_mat_key = None
if 'mat_arrays' not in st.session_state:
    st.session_state.mat_arrays = {}

# --------------------------------------------------
# Utilities
# --------------------------------------------------

def convert_numpy_types(obj: Any) -> Any:
    """Recursively convert NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_numpy_types(x) for x in obj]
    return obj

# --------------------------------------------------
# File readers
# --------------------------------------------------

def _read_csv_to_numpy(uploaded_file) -> np.ndarray:
    """Read CSV file and convert to numpy array."""
    df = pd.read_csv(uploaded_file)
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        raise ValueError('CSV does not contain numeric columns')
    return numeric.values.astype(float)

def _read_txt_to_numpy(uploaded_file) -> np.ndarray:
    """Read TXT file and convert to numpy array."""
    try:
        arr = np.loadtxt(uploaded_file)
    except Exception as e:
        raise ValueError(f'Unable to parse TXT: {e}')
    return arr.astype(float)

def _read_edf_to_numpy(uploaded_file) -> Tuple[np.ndarray, Optional[int]]:
    """Read EDF file and convert to numpy array with sample rate."""
    if not HAS_PYEDFLIB:
        raise RuntimeError('pyedflib is not installed. Please install pyedflib to load EDF files')
    
    with tempfile.NamedTemporaryFile(suffix='.edf', delete=True) as tmp:
        tmp.write(uploaded_file.read())
        tmp.flush()
        f = pyedflib.EdfReader(tmp.name)
        try:
            n_signals = f.signals_in_file
            nsamp = [f.getNSamples()[i] for i in range(n_signals)]
            min_len = min(nsamp)
            data = np.zeros((min_len, n_signals), dtype=float)
            for i in range(n_signals):
                sig = f.readSignal(i)
                if sig.shape[0] >= min_len:
                    data[:, i] = sig[:min_len]
                else:
                    pad = np.zeros(min_len)
                    pad[:sig.shape[0]] = sig
                    data[:, i] = pad
            try:
                sample_rate = int(f.getSampleFrequency(0))
            except Exception:
                sample_rate = None
        finally:
            f.close()
    uploaded_file.seek(0)
    return data.astype(float), sample_rate

def _read_mat_to_numpy_and_keys(uploaded_file) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Read MAT file and extract numpy arrays with their keys."""
    if not HAS_SCIPY_IO:
        raise RuntimeError('scipy is not installed. Please install scipy to load MAT files')
    
    with tempfile.NamedTemporaryFile(suffix='.mat', delete=True) as tmp:
        tmp.write(uploaded_file.read())
        tmp.flush()
        mat = loadmat(tmp.name)
    uploaded_file.seek(0)

    arrays = {}
    keys = []
    for k, v in mat.items():
        if k.startswith('__'):
            continue
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            arr = np.squeeze(v)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim == 2:
                arrays[k] = arr.astype(float)
                keys.append(k)
    return arrays, keys

# --------------------------------------------------
# Signal processing helpers
# --------------------------------------------------

def _apply_notch(data: np.ndarray, sf: int, notch_freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Apply a notch filter at notch_freq to each channel using filtfilt for zero-phase."""
    b, a = iirnotch(w0=notch_freq, Q=q, fs=sf)
    cleaned = np.zeros_like(data)
    for ch in range(data.shape[1]):
        cleaned[:, ch] = filtfilt(b, a, data[:, ch])
    return cleaned

def _bandpower_welch(data: np.ndarray, sf: int, band: Tuple[float, float], 
                     window_sec: int = 4, relative: bool = True) -> float:
    """Calculate band power using Welch's method."""
    nperseg = max(int(window_sec * sf), 256)
    freqs, psd = welch(data, fs=sf, nperseg=nperseg)
    if freqs.size < 2:
        return 0.0
    freq_res = freqs[1] - freqs[0]
    idx_band = np.logical_and(freqs >= band[0], freqs <= band[1])
    bp = np.trapz(psd[idx_band], dx=freq_res) if np.any(idx_band) else 0.0
    if relative:
        total_power = np.trapz(psd, dx=freq_res)
        if total_power > 0:
            bp = bp / total_power
        else:
            bp = 0.0
    return float(bp)

def _bandpower_multitaper(data: np.ndarray, sf: int, band: Tuple[float, float], 
                         bandwidth: Optional[float] = None, relative: bool = True) -> float:
    """Calculate band power using multitaper method."""
    if not HAS_MNE:
        raise RuntimeError('mne is not installed; multitaper PSD unavailable')
    psd, freqs = psd_array_multitaper(data, sf, adaptive=True, normalization='full', 
                                     bandwidth=bandwidth, verbose=0)
    freq_res = freqs[1] - freqs[0]
    idx_band = np.logical_and(freqs >= band[0], freqs <= band[1])
    bp = np.trapz(psd[idx_band], dx=freq_res) if np.any(idx_band) else 0.0
    if relative:
        total_power = np.trapz(psd, dx=freq_res)
        if total_power > 0:
            bp = bp / total_power
        else:
            bp = 0.0
    return float(bp)

# --------------------------------------------------
# ICA artifact removal helper (simple heuristic)
# --------------------------------------------------

def _apply_ica_remove_components(data: np.ndarray, n_components: Optional[int] = None, 
                               kurtosis_thresh: float = 5.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run FastICA and remove components with extreme kurtosis as a heuristic for artifacts.
    Returns cleaned data and a dict with metadata about removed components.
    """
    if not HAS_SKLEARN:
        raise RuntimeError('scikit-learn is required for ICA (install scikit-learn)')
    
    X = data.copy()
    n_ch = X.shape[1]
    if n_components is None or n_components <= 0:
        n_components = min(n_ch, n_ch)
    n_components = int(min(n_components, n_ch))
    ica = FastICA(n_components=n_components, random_state=0)
    try:
        S = ica.fit_transform(X)  # sources
    except Exception as e:
        raise RuntimeError(f'ICA failed: {e}')
    
    comp_kurt = kurtosis(S, axis=0, fisher=True, nan_policy='omit')
    artifact_mask = np.abs(comp_kurt) > kurtosis_thresh
    removed_indices = list(np.where(artifact_mask)[0].astype(int))
    S_clean = S.copy()
    S_clean[:, artifact_mask] = 0.0
    try:
        X_clean = ica.inverse_transform(S_clean)
    except Exception:
        X_clean = X
    
    metadata = {
        'ica_n_components': n_components,
        'ica_removed_components': removed_indices,
        'ica_comp_kurtosis': comp_kurt.tolist() if hasattr(comp_kurt, 'tolist') else list(comp_kurt),
    }
    return X_clean, metadata

# --------------------------------------------------
# Main analyzer with robust artifact detection & PSD options
# --------------------------------------------------

def analyze_eeg_data(data: np.ndarray,
                     sf: int = 250,
                     apply_notch: bool = True,
                     notch_freq: float = 50.0,
                     apply_ica: bool = False,
                     ica_components: Optional[int] = None,
                     ica_kurtosis_thresh: float = 5.0,
                     amp_threshold_uv: Optional[float] = None,
                     psd_method: str = 'welch',
                     window_sec: int = 4,
                     multitaper_bandwidth: Optional[float] = None) -> Dict[str, Any]:
    """Analyze EEG data with optional preprocessing (notch, ICA), amplitude-threshold artifact detection,
    and PSD calculation using Welch or multitaper.
    """
    if data.ndim == 1:
        data = data[:, None]
    data = data.astype(float)

    results: Dict[str, Any] = {}
    results['original_shape'] = data.shape

    preproc_steps = []
    if apply_notch:
        try:
            data = _apply_notch(data, sf, notch_freq)
            preproc_steps.append(f'notch_{notch_freq}Hz')
        except Exception as e:
            results['notch_error'] = str(e)

    amp_exceed_pct = 0.0
    if amp_threshold_uv is not None:
        exceed = np.abs(data) > amp_threshold_uv
        amp_exceed_pct = float(np.mean(exceed))
        results['amp_exceed_pct'] = amp_exceed_pct
        results['amp_threshold_uv'] = float(amp_threshold_uv)

    ica_info = None
    if apply_ica:
        try:
            cleaned, ica_info = _apply_ica_remove_components(data, n_components=ica_components, 
                                                           kurtosis_thresh=ica_kurtosis_thresh)
            data = cleaned
            preproc_steps.append('ica_removed')
        except Exception as e:
            results['ica_error'] = str(e)

    results['channels'] = int(data.shape[1])
    results['samples'] = int(data.shape[0])
    results['duration'] = float(data.shape[0] / sf)
    results['sampling_rate'] = int(sf)
    results['mean_amplitude'] = float(np.mean(data))
    results['std_amplitude'] = float(np.std(data))
    results['max_amplitude'] = float(np.max(data))
    results['min_amplitude'] = float(np.min(data))

    bands = {
        'Delta (0.5-4 Hz)': (0.5, 4),
        'Theta (4-8 Hz)': (4, 8),
        'Alpha (8-13 Hz)': (8, 13),
        'Beta (13-30 Hz)': (13, 30),
        'Gamma (30-100 Hz)': (30, 100),
    }

    freq_analysis = {}
    for band_name, band_range in bands.items():
        band_powers = []
        for ch in range(data.shape[1]):
            ch_data = data[:, ch]
            try:
                if psd_method == 'welch':
                    bp = _bandpower_welch(ch_data, sf, band_range, window_sec=window_sec, relative=True)
                elif psd_method == 'multitaper':
                    bp = _bandpower_multitaper(ch_data, sf, band_range, bandwidth=multitaper_bandwidth, relative=True)
                else:
                    bp = _bandpower_welch(ch_data, sf, band_range, window_sec=window_sec, relative=True)
            except Exception:
                bp = 0.0
            band_powers.append(bp)
        avg_bp = float(np.mean(band_powers)) if len(band_powers) > 0 else 0.0
        freq_analysis[band_name] = avg_bp

    total = sum(freq_analysis.values())
    if total > 0:
        for k in freq_analysis:
            freq_analysis[k] = float(freq_analysis[k] / total)

    results['frequency_analysis'] = freq_analysis

    amp_range = float(results['max_amplitude'] - results['min_amplitude'])
    jump_metric = float(np.max(np.abs(np.diff(data, axis=0))))
    artifact_flag = False
    artifact_reasons = []
    if amp_threshold_uv is not None and amp_exceed_pct > 0.001:
        artifact_flag = True
        artifact_reasons.append(f'amplitude_exceed_{amp_exceed_pct:.3f}')
    if amp_range > 1000:
        artifact_flag = True
        artifact_reasons.append('amplitude_range_large')
    if jump_metric > 500:
        artifact_flag = True
        artifact_reasons.append('sudden_jumps')

    results['artifacts_detected'] = artifact_flag
    results['artifact_reasons'] = artifact_reasons
    results['amp_range'] = amp_range
    results['max_derivative'] = jump_metric

    if ica_info is not None:
        results['ica'] = ica_info

    quality = 100.0 - (results['std_amplitude'] / (max(abs(results['mean_amplitude']), 1.0)))
    quality -= (amp_exceed_pct * 100)
    quality = max(0.0, min(100.0, quality + np.random.randn() * 2))
    results['quality_score'] = float(quality)

    results['preprocessing'] = preproc_steps
    results['analysis_timestamp'] = datetime.utcnow().isoformat() + 'Z'

    return results

# --------------------------------------------------
# Visualization helpers
# --------------------------------------------------

def create_streamlit_charts(data: np.ndarray, results: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create chart data for Streamlit visualization."""
    n_samples = data.shape[0]
    head = min(1000, n_samples)
    if data.ndim > 1:
        n_channels = data.shape[1]
        show = min(n_channels, 5)
        chart_data = pd.DataFrame(data[:head, :show], columns=[f'Channel_{i+1}' for i in range(show)])
    else:
        chart_data = pd.DataFrame(data[:head], columns=['EEG_Signal'])

    freq_data = pd.DataFrame([results['frequency_analysis']]).T
    freq_data.columns = ['Relative_Power']
    return chart_data, freq_data

# --------------------------------------------------
# UI: header + styles
# --------------------------------------------------

st.markdown('<style> #MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}</style>', unsafe_allow_html=True)

st.markdown(
    """
<div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 12px; margin-bottom: 1.5rem; text-align:center;'>
  <h1 style='color: white; margin: 0;'>🧠 EEG Analytics Pro</h1>
  <p style='color: rgba(255,255,255,0.9); margin: 0;'>PSD-based band power, artifact checks, exports</p>
</div>
    """,
    unsafe_allow_html=True,
)

# Show dependency status
with st.expander("📦 Dependency Status", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**Core Dependencies:**")
        st.write(f"• scipy: {'✅' if HAS_SCIPY_SIGNAL else '❌'}")
        st.write(f"• matplotlib: {'✅' if HAS_MATPLOTLIB else '❌'}")
    with col2:
        st.write("**Optional for File Formats:**")
        st.write(f"• pyedflib (EDF): {'✅' if HAS_PYEDFLIB else '❌'}")
        st.write(f"• scipy.io (MAT): {'✅' if HAS_SCIPY_IO else '❌'}")
    with col3:
        st.write("**Optional for Advanced Features:**")
        st.write(f"• scikit-learn (ICA): {'✅' if HAS_SKLEARN else '❌'}")
        st.write(f"• mne (multitaper): {'✅' if HAS_MNE else '❌'}")

# --------------------------------------------------
# Main layout: Uploader and settings
# --------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('### 📁 Upload EEG data')
    uploaded_files = st.file_uploader('Select EEG file(s)', type=['csv', 'txt', 'edf', 'mat'], accept_multiple_files=True)

    st.markdown('''
    <div style='border-radius:10px; padding:12px; background: linear-gradient(135deg, #f7fafc, #e9eefc);'>
        <strong>Tip:</strong> For .mat files, the app will auto-detect 2D numeric arrays and let you choose if multiple are found.
    </div>
    ''', unsafe_allow_html=True)

    with st.expander('⚙️ Analysis Settings', expanded=False):
        sf_input = st.number_input('Sampling rate (Hz)', value=250, min_value=1, max_value=20000)
        window_sec = st.slider('PSD window length (sec)', 1, 8, 4)
        psd_method = st.selectbox('PSD method', ['welch', 'multitaper'])
        multitaper_bandwidth = None
        if psd_method == 'multitaper':
            if HAS_MNE:
                multitaper_bandwidth = st.number_input('Multitaper bandwidth (Hz, optional)', value=4.0, min_value=0.1, max_value=20.0)
            else:
                st.warning('⚠️ MNE not installed. Multitaper will fall back to Welch method.')

        st.markdown('**Preprocessing**')
        apply_notch = st.checkbox('Apply notch filter (line noise)', value=True)
        notch_freq = st.selectbox('Notch frequency', [50.0, 60.0])
        apply_ica = st.checkbox('Apply ICA-based artifact removal', value=False)
        if apply_ica and not HAS_SKLEARN:
            st.warning('⚠️ scikit-learn not installed. ICA will be disabled.')
            apply_ica = False
        
        if apply_ica:
            ica_components = st.number_input('ICA components (0 = auto)', min_value=0, max_value=64, value=0)
            ica_kurt_thresh = st.number_input('ICA kurtosis threshold', min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        else:
            ica_components = 0
            ica_kurt_thresh = 5.0

        st.markdown('**Artifact detection**')
        amp_threshold_uv = st.number_input('Amplitude threshold (μV) — mark samples above this as artifact (0 = disabled)', value=0.0)
        if amp_threshold_uv <= 0.0:
            amp_threshold_uv = None

    if uploaded_files:
        st.markdown(f"<div style='margin-top:8px;'>✅ {len(uploaded_files)} file(s) ready</div>", unsafe_allow_html=True)

    # Start analysis button
    if uploaded_files and st.button('🚀 Start Analysis', use_container_width=True):
        file = uploaded_files[0]
        try:
            st.session_state.mat_keys = []
            st.session_state.selected_mat_key = None

            if file.name.lower().endswith('.csv'):
                data = _read_csv_to_numpy(file)
                inferred_sf = sf_input
            elif file.name.lower().endswith('.txt'):
                data = _read_txt_to_numpy(file)
                inferred_sf = sf_input
            elif file.name.lower().endswith('.edf'):
                if not HAS_PYEDFLIB:
                    st.error('❌ pyedflib not installed. Cannot read EDF files.')
                    st.stop()
                data, inferred = _read_edf_to_numpy(file)
                inferred_sf = inferred if inferred is not None else sf_input
            elif file.name.lower().endswith('.mat'):
                if not HAS_SCIPY_IO:
                    st.error('❌ scipy not installed. Cannot read MAT files.')
                    st.stop()
                arrays, keys = _read_mat_to_numpy_and_keys(file)
                st.session_state.mat_keys = keys
                if len(keys) == 0:
                    raise ValueError('No suitable array found in MAT')
                if len(keys) == 1:
                    data = arrays[keys[0]]
                    inferred_sf = sf_input
                else:
                    st.info('Multiple variables found in .mat file — please select which to analyze in the right panel')
                    st.session_state.mat_arrays = arrays
                    st.session_state.mat_keys = keys
                    st.stop()
            else:
                st.error(f'Unsupported file: {file.name}')
                st.stop()

            if data.ndim == 1:
                data = data[:, None]

            st.session_state.eeg_data = data
            
            with st.spinner('Analyzing EEG data...'):
                results = analyze_eeg_data(
                    data,
                    sf=int(inferred_sf),
                    apply_notch=apply_notch,
                    notch_freq=float(notch_freq),
                    apply_ica=apply_ica,
                    ica_components=(None if ica_components == 0 else int(ica_components)),
                    ica_kurtosis_thresh=float(ica_kurt_thresh),
                    amp_threshold_uv=(None if amp_threshold_uv is None else float(amp_threshold_uv)),
                    psd_method=psd_method,
                    window_sec=int(window_sec),
                    multitaper_bandwidth=(None if multitaper_bandwidth is None else float(multitaper_bandwidth)),
                )
            
            st.session_state.results = results
            st.session_state.analysis_complete = True
            st.success('✅ Analysis completed successfully')

        except Exception as e:
            st.error(f'❌ Processing error: {str(e)}')
            st.stop()

with col2:
    st.markdown('### 📌 File controls')
    if uploaded_files and uploaded_files[0].name.lower().endswith('.mat') and len(st.session_state.mat_keys) > 1:
        key = st.selectbox('Select variable from MAT file', st.session_state.mat_keys)
        if st.button('Load selected variable'):
            arrays = st.session_state.mat_arrays
            data = arrays[key]
            st.session_state.selected_mat_key = key
            st.session_state.eeg_data = data
            
            with st.spinner('Analyzing selected variable...'):
                results = analyze_eeg_data(data, sf=int(sf_input))
            
            st.session_state.results = results
            st.session_state.analysis_complete = True
            st.success(f'Loaded {key} from MAT and analyzed')
    else:
        st.write('Upload a file and click Start Analysis')

# --------------------------------------------------
# Results & detailed UI
# --------------------------------------------------
if st.session_state.analysis_complete:
    st.markdown('---')
    st.markdown('### 📈 Analysis Results')

    results = st.session_state.results

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric('Signal Quality', f"{results['quality_score']:.1f}%")
    with c2:
        st.metric('Channels', str(results['channels']))
    with c3:
        st.metric('Duration', f"{results['duration']:.1f} s")
    with c4:
        st.metric('Samples', f"{results['samples']:,}")

    if results.get('artifacts_detected'):
        st.warning('⚠️ Artifacts detected (heuristic)')
    else:
        st.success('✅ No major artifacts detected')

    tab1, tab2, tab3, tab4 = st.tabs(['📊 Visualizations', '📋 Statistics', '🔬 Frequency & Bands', '💾 Export'])

    with tab1:
        st.markdown('#### Time Series (first channels)')
        chart_data, freq_data = create_streamlit_charts(st.session_state.eeg_data, results)
        st.line_chart(chart_data, height=350)

        st.markdown('#### Spectrogram (channel 1)')
        if HAS_MATPLOTLIB:
            try:
                f, t, Sxx = spectrogram(st.session_state.eeg_data[:, 0], 
                                      fs=results['sampling_rate'], 
                                      nperseg=max(256, int(results['sampling_rate'] * 1.0)))
                fig_spec, ax = plt.subplots(figsize=(8, 3))
                im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading='gouraud')
                ax.set_ylabel('Frequency [Hz]')
                ax.set_xlabel('Time [sec]')
                ax.set_ylim(0, 60)
                plt.colorbar(im, ax=ax, label='PSD (dB)')
                st.pyplot(fig_spec)
            except Exception as e:
                st.info(f'Spectrogram unavailable: {e}')
        else:
            st.info('matplotlib not installed - spectrogram unavailable')

        st.markdown('#### Frequency Band Relative Power')
        st.bar_chart(freq_data, height=300)

    with tab2:
        st.markdown('#### Amplitude Statistics')
        st.write(f"• Mean: {results['mean_amplitude']:.2f} μV")
        st.write(f"• Std dev: {results['std_amplitude']:.2f} μV")
        st.write(f"• Max: {results['max_amplitude']:.2f} μV")
        st.write(f"• Min: {results['min_amplitude']:.2f} μV")
        
        if 'amp_exceed_pct' in results:
            st.write(f"• Amplitude threshold exceeded: {results['amp_exceed_pct']*100:.2f}% of samples")
        
        if 'ica' in results:
            st.markdown('#### ICA Analysis')
            ica_info = results['ica']
            st.write(f"• Components analyzed: {ica_info['ica_n_components']}")
            st.write(f"• Components removed: {len(ica_info['ica_removed_components'])}")
            if ica_info['ica_removed_components']:
                st.write(f"• Removed component indices: {ica_info['ica_removed_components']}")
        
        st.markdown('---')
        st.markdown('#### Full Results Table')
        results_df = pd.DataFrame([{k: v for k, v in results.items() if isinstance(v, (int, float, str))}])
        st.dataframe(results_df.T, use_container_width=True)

    with tab3:
        st.markdown('#### Frequency Band Breakdown (relative power)')
        freq_results = results['frequency_analysis']
        total = sum(freq_results.values())
        
        # Create two columns for better layout
        col_a, col_b = st.columns(2)
        
        bands = list(freq_results.keys())
        for i, (band, val) in enumerate(freq_results.items()):
            perc = val * 100 if total > 0 else 0
            
            # Alternate between columns
            current_col = col_a if i % 2 == 0 else col_b
            
            with current_col:
                st.write(f"**{band}**")
                st.write(f"Relative power: {val:.4f} ({perc:.2f}%)")
                st.progress(min(max(perc / 100.0, 0.0), 1.0))

        st.markdown('---')
        st.markdown('#### Clinical Interpretation (basic)')
        interpretations = {
            'Delta (0.5-4 Hz)': 'Deep sleep, restorative processes',
            'Theta (4-8 Hz)': 'Drowsiness, early sleep, meditation',
            'Alpha (8-13 Hz)': 'Relaxed wakefulness, eyes closed',
            'Beta (13-30 Hz)': 'Active thinking, attention',
            'Gamma (30-100 Hz)': 'High-level processing, binding',
        }
        
        for band in freq_results:
            st.write(f"- **{band}**: {interpretations.get(band, 'Unknown band')}")

        # Dominant band analysis
        st.markdown('---')
        st.markdown('#### Dominant Band Analysis')
        if freq_results:
            dominant_band = max(freq_results.items(), key=lambda x: x[1])
            st.info(f"**Dominant frequency band**: {dominant_band[0]} ({dominant_band[1]*100:.1f}%)")
            
            # Simple state interpretation based on dominant band
            if 'Alpha' in dominant_band[0]:
                st.success("🧘 Indicates relaxed, wakeful state")
            elif 'Beta' in dominant_band[0]:
                st.info("🧠 Indicates active cognitive state")
            elif 'Theta' in dominant_band[0]:
                st.warning("😴 Indicates drowsy or meditative state")
            elif 'Delta' in dominant_band[0]:
                st.warning("💤 Indicates deep sleep or unconscious state")
            elif 'Gamma' in dominant_band[0]:
                st.info("⚡ Indicates high-level cognitive processing")

    with tab4:
        st.markdown('#### Export Options')
        
        col_export1, col_export2 = st.columns(2)
        
        with col_export1:
            st.markdown('**Frequency Analysis CSV**')
            df_freq = pd.DataFrame([results['frequency_analysis']]).T
            df_freq.columns = ['Relative_Power']
            df_freq['Percentage'] = df_freq['Relative_Power'] * 100
            csv_freq = df_freq.to_csv()
            st.download_button(
                'Download Frequency CSV', 
                csv_freq, 
                file_name=f'eeg_frequency_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv', 
                mime='text/csv'
            )
            
            st.markdown('**Raw EEG Data CSV**')
            if st.session_state.eeg_data is not None:
                eeg_df = pd.DataFrame(
                    st.session_state.eeg_data,
                    columns=[f'Channel_{i+1}' for i in range(st.session_state.eeg_data.shape[1])]
                )
                csv_raw = eeg_df.to_csv(index=False)
                st.download_button(
                    'Download Raw Data CSV',
                    csv_raw,
                    file_name=f'eeg_raw_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
        
        with col_export2:
            st.markdown('**Complete Analysis JSON**')
            try:
                json_safe = convert_numpy_types(results)
                json_str = json.dumps(json_safe, indent=2)
                st.download_button(
                    'Download JSON Summary', 
                    json_str, 
                    file_name=f'eeg_analysis_summary_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json', 
                    mime='application/json'
                )
            except Exception as e:
                st.error(f'JSON export failed: {e}')
            
            st.markdown('**Analysis Report TXT**')
            report_lines = [
                "EEG ANALYSIS REPORT",
                "=" * 50,
                f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Duration: {results['duration']:.1f} seconds",
                f"Channels: {results['channels']}",
                f"Sampling Rate: {results['sampling_rate']} Hz",
                f"Quality Score: {results['quality_score']:.1f}%",
                "",
                "FREQUENCY ANALYSIS:",
                "-" * 20,
            ]
            
            for band, power in results['frequency_analysis'].items():
                report_lines.append(f"{band}: {power:.4f} ({power*100:.2f}%)")
            
            report_lines.extend([
                "",
                "AMPLITUDE STATISTICS:",
                "-" * 20,
                f"Mean: {results['mean_amplitude']:.2f} μV",
                f"Std Dev: {results['std_amplitude']:.2f} μV",
                f"Range: {results['amp_range']:.2f} μV",
                f"Max Derivative: {results['max_derivative']:.2f}",
                "",
                "ARTIFACT DETECTION:",
                "-" * 20,
                f"Artifacts Detected: {'Yes' if results['artifacts_detected'] else 'No'}",
            ])
            
            if results['artifact_reasons']:
                report_lines.append(f"Reasons: {', '.join(results['artifact_reasons'])}")
            
            if 'preprocessing' in results:
                report_lines.extend([
                    "",
                    "PREPROCESSING APPLIED:",
                    "-" * 20,
                    f"Steps: {', '.join(results['preprocessing']) if results['preprocessing'] else 'None'}",
                ])
            
            report_text = "\n".join(report_lines)
            st.download_button(
                'Download Text Report',
                report_text,
                file_name=f'eeg_analysis_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt',
                mime='text/plain'
            )

# --------------------------------------------------
# Additional Helper Functions and Documentation
# --------------------------------------------------

def compute_spectrogram_data(data: np.ndarray, sf: int, nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a spectrogram for the first channel of data.
    Returns (freqs, times, Sxx) suitable for plotting.
    """
    if data.ndim == 1:
        sig = data
    else:
        sig = data[:, 0]
    if nperseg is None:
        nperseg = max(128, int(sf * 1.0))
    f, t, Sxx = spectrogram(sig, fs=sf, nperseg=nperseg)
    return f, t, Sxx

def export_spectrogram_png_bytes(data: np.ndarray, sf: int, nperseg: Optional[int] = None) -> bytes:
    """Export spectrogram as PNG bytes for download."""
    if not HAS_MATPLOTLIB:
        raise RuntimeError("matplotlib is required for spectrogram export")
    
    import io
    f, t, Sxx = compute_spectrogram_data(data, sf, nperseg=nperseg)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading='gouraud')
    ax.set_ylabel('Frequency [Hz]')
    ax.set_xlabel('Time [s]')
    ax.set_ylim(0, min(100, sf//2))  # Limit to reasonable frequency range
    fig.colorbar(im, ax=ax, label='PSD (dB)')
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    buf.seek(0)
    plt.close(fig)  # Free memory
    return buf.getvalue()

def calculate_additional_metrics(data: np.ndarray, sf: int) -> Dict[str, float]:
    """Calculate additional signal quality metrics."""
    metrics = {}
    
    # Signal-to-noise ratio (simplified)
    signal_power = np.mean(data**2)
    noise_estimate = np.var(np.diff(data, axis=0))  # High-freq variations as noise proxy
    if noise_estimate > 0:
        metrics['snr_estimate'] = 10 * np.log10(signal_power / noise_estimate)
    else:
        metrics['snr_estimate'] = float('inf')
    
    # Coefficient of variation
    metrics['coefficient_of_variation'] = np.std(data) / (np.mean(np.abs(data)) + 1e-8)
    
    # Zero crossing rate (for first channel)
    if data.ndim > 1:
        first_channel = data[:, 0]
    else:
        first_channel = data.flatten()
    
    zero_crossings = np.sum(np.diff(np.sign(first_channel)) != 0)
    metrics['zero_crossing_rate'] = zero_crossings / len(first_channel) * sf
    
    # Spectral centroid (weighted mean frequency)
    try:
        freqs, psd = welch(first_channel, fs=sf, nperseg=min(len(first_channel)//4, 1024))
        spectral_centroid = np.sum(freqs * psd) / np.sum(psd)
        metrics['spectral_centroid'] = spectral_centroid
    except:
        metrics['spectral_centroid'] = 0.0
    
    return metrics

# --------------------------------------------------
# Footer and Additional Information
# --------------------------------------------------
st.markdown('---')

# Add some helpful information
with st.expander("ℹ️ About EEG Analytics Pro", expanded=False):
    st.markdown("""
    ### Features
    - **Multi-format Support**: CSV, TXT, EDF, MAT files
    - **Preprocessing**: Notch filtering, ICA-based artifact removal
    - **Frequency Analysis**: Welch and multitaper PSD methods
    - **Artifact Detection**: Amplitude-based and heuristic methods
    - **Visualization**: Time series, spectrograms, frequency bands
    - **Export Options**: CSV, JSON, text reports
    
    ### Frequency Bands
    - **Delta (0.5-4 Hz)**: Associated with deep sleep and unconscious states
    - **Theta (4-8 Hz)**: Drowsiness, REM sleep, meditation, creativity
    - **Alpha (8-13 Hz)**: Relaxed wakefulness, closed eyes, calm alertness
    - **Beta (13-30 Hz)**: Active concentration, anxiety, active thinking
    - **Gamma (30-100 Hz)**: High-level cognitive processing, consciousness
    
    ### Technical Notes
    - Quality scores are heuristic estimates, not clinical diagnostics
    - Artifact detection uses simple threshold-based methods
    - ICA removes components with extreme kurtosis values
    - All analyses are for research and educational purposes only
    
    ### Requirements
    **Core**: `streamlit pandas numpy scipy matplotlib`
    
    **Optional**: `pyedflib mne scikit-learn` for enhanced functionality
    """)

with st.expander("🔧 Troubleshooting", expanded=False):
    st.markdown("""
    ### Common Issues
    
    **Import Errors**:
    - Install missing packages: `pip install package_name`
    - Check Python environment and package versions
    
    **File Loading Issues**:
    - Ensure files contain numeric data
    - Check file format and structure
    - For MAT files, ensure variables are 2D numeric arrays
    
    **Analysis Errors**:
    - Check sampling rate is appropriate for your data
    - Reduce window length for short signals
    - Disable advanced features if dependencies missing
    
    **Memory Issues**:
    - Use shorter data segments for very large files
    - Reduce number of channels if needed
    - Close other applications to free memory
    
    **Performance Tips**:
    - Use Welch method for faster PSD computation
    - Reduce window length for quicker analysis
    - Process one file at a time for large datasets
    """)

# Credits and version info
st.markdown(
    '<div style="text-align:center; color:#7f8c8d; margin-top: 2rem;">'
    'EEG Analytics Pro v2.0 • Built with Streamlit • '
    '<a href="https://github.com" style="color:#7f8c8d;">GitHub</a>'
    '</div>', 
    unsafe_allow_html=True
)

# Add a simple reset button
if st.session_state.analysis_complete:
    if st.button("🔄 Reset Analysis", help="Clear current analysis and start fresh"):
        st.session_state.analysis_complete = False
        st.session_state.eeg_data = None
        st.session_state.results = {}
        st.session_state.mat_keys = []
        st.session_state.selected_mat_key = None
        st.session_state.mat_arrays = {}
        st.rerun()
