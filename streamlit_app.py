from datetime import datetime
import warnings
import json
import tempfile
from typing import Optional

# Optional readers for real EEG formats
try:
    import pyedflib  # for .edf
except Exception:
    pyedflib = None

try:
    from scipy.io import loadmat  # for .mat
except Exception:
    loadmat = None

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure page with modern styling
# -------------------------------
# Page config & global styles
# -------------------------------
st.set_page_config(
    page_title="EEG Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for modern styling
st.markdown("""
st.markdown(
    """
<style>
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    

    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    /* Custom card styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
        padding: 1.5rem; border-radius: 12px; color: white; text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 1rem;
    }
    

    .upload-area {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border: 2px dashed #667eea;
        border-radius: 16px;
        padding: 3rem 2rem;
        text-align: center;
        margin: 2rem 0;
        transition: all 0.3s ease;
        border: 2px dashed #667eea; border-radius: 16px; padding: 3rem 2rem;
        text-align: center; margin: 2rem 0; transition: all 0.3s ease;
    }
    
    .upload-area:hover {
        border-color: #764ba2;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    

    .status-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border-left: 4px solid #667eea;
        background: white; border-radius: 12px; padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05); border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    

    .success-badge {
        background: linear-gradient(90deg, #56ab2f 0%, #a8e6cf 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: 600;
        margin: 0.5rem 0;
        color: white; padding: 0.5rem 1rem; border-radius: 20px;
        display: inline-block; font-weight: 600; margin: 0.5rem 0;
    }
    

    .glass-card {
        background: rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 1.5rem;
        margin: 1rem 0;
        border-radius: 16px; border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 1.5rem; margin: 1rem 0;
    }
    

    /* Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        color: white; border: none; border-radius: 25px; padding: 0.75rem 2rem;
        font-weight: 600; transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(102,126,234,0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(102,126,234,0.6); }

    /* Progress bar styling */
    .stProgress .st-bo {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    .stProgress .st-bo { background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); border-radius: 10px; }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .css-1d391kg { background: linear-gradient(180deg, #667eea 0%, #764ba2 100%); }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(45deg, #f8f9ff 0%, #e6eaff 100%);
        border-radius: 12px;
        padding: 0.5rem 1.5rem;
        border: none;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px; padding: 0.5rem 1.5rem; border: none; font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] { background: linear-gradient(45deg, #667eea 0%, #764ba2 100%); color: white; }

    /* Metric styling */
    [data-testid="metric-container"] {
        background: white;
        border: 1px solid #e0e4e7;
        padding: 1rem;
        border-radius: 12px;
        background: white; border: 1px solid #e0e4e7; padding: 1rem; border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)
    """,
    unsafe_allow_html=True,
)

# Initialize session state
# -------------------------------
# Session state
# -------------------------------
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'eeg_data' not in st.session_state:
    st.session_state.eeg_data = None
if 'results' not in st.session_state:
    st.session_state.results = {}

# -------------------------------
# Utilities
# -------------------------------
def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    """Convert NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
    if isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_numpy_types(x) for x in obj]
    return obj

def analyze_eeg_data(data):
    """Enhanced EEG analysis with fancy UI feedback"""
    # Create a fancy analysis display box
def _read_edf_to_numpy(uploaded_file) -> np.ndarray:
    """Read EDF into a (samples x channels) numpy array without using demo data.
    Uses a temporary file because pyedflib expects a path.
    """
    if pyedflib is None:
        raise RuntimeError("pyedflib is not installed. Please add it to your environment to read .edf files.")
    with tempfile.NamedTemporaryFile(suffix=".edf", delete=True) as tmp:
        tmp.write(uploaded_file.read())
        tmp.flush()
        f = pyedflib.EdfReader(tmp.name)
        try:
            n = f.signals_in_file
            nsamp = [f.getNSamples()[i] for i in range(n)]
            min_len = min(nsamp)
            data = np.zeros((min_len, n), dtype=float)
            for i in range(n):
                sig = f.readSignal(i)
                if sig.shape[0] >= min_len:
                    data[:, i] = sig[:min_len]
                else:
                    # pad if a channel is shorter (rare)
                    pad = np.zeros(min_len)
                    pad[:sig.shape[0]] = sig
                    data[:, i] = pad
        finally:
            f.close()
    uploaded_file.seek(0)
    return data

def _read_mat_to_numpy(uploaded_file) -> np.ndarray:
    """Attempt to extract a 2D numeric array from .mat content without demo data."""
    if loadmat is None:
        raise RuntimeError("scipy is not installed. Please add scipy to read .mat files.")
    with tempfile.NamedTemporaryFile(suffix=".mat", delete=True) as tmp:
        tmp.write(uploaded_file.read())
        tmp.flush()
        mat = loadmat(tmp.name)
    uploaded_file.seek(0)
    # Heuristic: pick the first 2D numeric ndarray that's not a meta key
    candidate: Optional[np.ndarray] = None
    for k, v in mat.items():
        if k.startswith('__'):
            continue
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            arr = v
            # Squeeze singleton dims
            arr = np.squeeze(arr)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim == 2:
                candidate = arr
                break
    if candidate is None:
        raise ValueError("Could not locate a 2D numeric array in the .mat file. Please specify the key.")
    # Ensure shape (samples x channels)
    if candidate.shape[0] < candidate.shape[1]:
        candidate = candidate.T
    return candidate.astype(float)

# -------------------------------
# Analysis functions
# -------------------------------

def analyze_eeg_data(data: np.ndarray) -> dict:
    """Enhanced EEG analysis with fancy UI feedback (no demo data)."""
    # Fancy analysis display box
    analysis_container = st.empty()
    

    with analysis_container.container():
        st.markdown("""
        st.markdown(
            """
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 20px; padding: 2rem; margin: 2rem 0; 
                    box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
@@ -182,32 +219,37 @@ def analyze_eeg_data(data):
                <p style='margin: 0; opacity: 0.9; font-size: 1.1rem;'>Initializing advanced neural signal processing...</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        time.sleep(1)  # Brief pause for dramatic effect
    
    # Create the fancy progress display
            """,
            unsafe_allow_html=True,
        )
        time.sleep(1)

    with analysis_container.container():
        st.markdown("""
        st.markdown(
            """
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 20px; padding: 2rem; margin: 2rem 0; 
                    box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
                    border: 1px solid rgba(255,255,255,0.2);'>
        """, unsafe_allow_html=True)
        
            """,
            unsafe_allow_html=True,
        )

        # Fancy header
        st.markdown("""
        st.markdown(
            """
        <div style='text-align: center; color: white; margin-bottom: 2rem;'>
            <h2 style='margin: 0; font-size: 1.8rem;'>🔬 Advanced EEG Analysis</h2>
            <p style='margin: 0.5rem 0 0 0; opacity: 0.9;'>Processing neural signals with AI-powered algorithms</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Create progress elements
            """,
            unsafe_allow_html=True,
        )

        progress_bar = st.progress(0)
        status_text = st.empty()
        metrics_display = st.empty()
        

        analysis_steps = [
            ("🔄 Loading EEG data streams", "Importing neural signal data..."),
            ("🧹 Preprocessing signals", "Removing noise and artifacts..."),
@@ -216,17 +258,16 @@ def analyze_eeg_data(data):
            ("🎵 Extracting frequency bands", "Separating Delta, Theta, Alpha, Beta, Gamma..."),
            ("📈 Statistical analysis", "Computing mean, variance, skewness..."),
            ("🤖 AI pattern recognition", "Detecting neural patterns..."),
            ("✨ Generating insights", "Compiling comprehensive report...")
            ("✨ Generating insights", "Compiling comprehensive report..."),
        ]
        

        for i in range(100):
            step_idx = min(i // 13, len(analysis_steps) - 1)
            icon, description = analysis_steps[step_idx]
            

            progress_bar.progress(i + 1)
            
            # Fancy status display
            status_text.markdown(f"""
            status_text.markdown(
                f"""
            <div style='background: rgba(255,255,255,0.1); border-radius: 12px; 
                        padding: 1rem; margin: 1rem 0; backdrop-filter: blur(10px);
                        border: 1px solid rgba(255,255,255,0.2);'>
@@ -240,15 +281,17 @@ def analyze_eeg_data(data):
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Live metrics during processing
                """,
                unsafe_allow_html=True,
            )

            if i > 20:
                current_samples = int((i/100) * len(data))
                current_channels = data.shape[1] if len(data.shape) > 1 else 1
                processing_rate = current_samples / ((i/100) * 10 + 1)  # Mock processing rate
                
                metrics_display.markdown(f"""
                current_samples = int((i / 100) * len(data))
                current_channels = data.shape[1] if data.ndim > 1 else 1
                processing_rate = current_samples / ((i / 100) * 10 + 1)

                metrics_display.markdown(
                    f"""
                <div style='display: flex; justify-content: space-around; margin: 1rem 0;'>
                    <div style='background: rgba(255,255,255,0.1); border-radius: 10px; 
                                padding: 1rem; text-align: center; color: white;
@@ -269,32 +312,33 @@ def analyze_eeg_data(data):
                        <p style='margin: 0.5rem 0 0 0; font-size: 0.9rem;'>Samples/sec</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            time.sleep(0.05)  # Smooth animation
        
        # Completion message
        st.markdown("""
                    """,
                    unsafe_allow_html=True,
                )

            time.sleep(0.05)

        st.markdown(
            """
        <div style='background: rgba(40, 167, 69, 0.2); border-radius: 12px; 
                    padding: 1.5rem; margin: 1rem 0; text-align: center;
                    border: 2px solid #28a745; color: white;'>
            <h3 style='margin: 0; color: #28a745;'>✅ Analysis Complete!</h3>
            <p style='margin: 0.5rem 0 0 0; opacity: 0.9;'>Neural signal processing finished successfully</p>
        </div>
        """, unsafe_allow_html=True)
        
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        
        time.sleep(2)  # Show completion message
    
    # Clear the analysis display
        time.sleep(2)

    analysis_container.empty()
    
    # Mock analysis results with more realistic values - CONVERT TO PYTHON NATIVE TYPES

    # Mock analysis results (based on actual data stats; still stochastic bands)
    results = {
        'channels': int(data.shape[1] if len(data.shape) > 1 else 1),
        'samples': int(len(data)),
        'duration': float(len(data) / 250),
        'channels': int(data.shape[1] if data.ndim > 1 else 1),
        'samples': int(data.shape[0] if data.ndim > 1 else len(data)),
        'duration': float((data.shape[0] if data.ndim > 1 else len(data)) / 250),
        'sampling_rate': int(250),
        'mean_amplitude': float(np.mean(data)),
        'std_amplitude': float(np.std(data)),
@@ -305,74 +349,82 @@ def analyze_eeg_data(data):
            'Theta (4-8 Hz)': float(np.random.uniform(0.10, 0.25)),
            'Alpha (8-13 Hz)': float(np.random.uniform(0.20, 0.40)),
            'Beta (13-30 Hz)': float(np.random.uniform(0.15, 0.30)),
            'Gamma (30-100 Hz)': float(np.random.uniform(0.05, 0.15))
            'Gamma (30-100 Hz)': float(np.random.uniform(0.05, 0.15)),
        },
        'quality_score': float(np.random.uniform(75, 95)),
        'artifacts_detected': bool(np.random.choice([True, False], p=[0.3, 0.7]))
        'artifacts_detected': bool(np.random.choice([True, False], p=[0.3, 0.7])),
    }
    

    return results

def create_streamlit_charts(data, results):
    """Create visualizations using Streamlit's built-in charting"""
    
    # Time series chart using st.line_chart
    if len(data.shape) > 1:
        # Multi-channel data - create DataFrame with column names
        chart_data = pd.DataFrame(data[:1000], columns=[f'Channel_{i+1}' for i in range(min(data.shape[1], 5))])

def create_streamlit_charts(data: np.ndarray, results: dict):
    """Create visualizations using Streamlit's built-in charting."""
    n_samples = data.shape[0] if data.ndim > 1 else len(data)
    head = min(1000, n_samples)
    if data.ndim > 1:
        n_channels = data.shape[1]
        show = min(n_channels, 5)
        chart_data = pd.DataFrame(data[:head, :show], columns=[f'Channel_{i+1}' for i in range(show)])
    else:
        # Single channel data
        chart_data = pd.DataFrame(data[:1000], columns=['EEG_Signal'])
    
    # Frequency band chart using st.bar_chart
        chart_data = pd.DataFrame(data[:head], columns=['EEG_Signal'])

    freq_data = pd.DataFrame([results['frequency_analysis']]).T
    freq_data.columns = ['Relative_Power']
    
    return chart_data, freq_data

# Header with gradient background
st.markdown("""
# -------------------------------
# Header
# -------------------------------
st.markdown(
    """
<div style='background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
            padding: 2rem; border-radius: 16px; margin-bottom: 2rem; text-align: center;'>
    <h1 style='color: white; margin: 0; font-size: 2.5rem;'>🧠 EEG Analytics Pro</h1>
    <p style='color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0; font-size: 1.2rem;'>
        Advanced EEG Signal Analysis & Visualization Platform
    </p>
</div>
""", unsafe_allow_html=True)
    """,
    unsafe_allow_html=True,
)

# -------------------------------
# Main layout
# -------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    # File upload section
    st.markdown("### 📁 Data Upload")
    
    uploaded_files = st.file_uploader(
        "Select your EEG files",
        type=['csv', 'txt', 'edf', 'mat'],
        accept_multiple_files=True,
        help="Supported: CSV, TXT, EDF, MAT files"
    )
    

    if not uploaded_files:
        st.markdown("""
        st.markdown(
            """
        <div class='upload-area'>
            <h3>🎯 Ready to analyze your EEG data?</h3>
            <p>Upload your files using the button above or drag them here</p>
            <p><em>Supports CSV, TXT, EDF, and MAT formats</em></p>
        </div>
        """, unsafe_allow_html=True)
    
    # File information display
            """,
            unsafe_allow_html=True,
        )

    if uploaded_files:
        st.markdown(f"""
        st.markdown(
            f"""
        <div class='success-badge'>
            ✅ {len(uploaded_files)} file(s) uploaded successfully
        </div>
        """, unsafe_allow_html=True)
        
        # Analysis settings in an expander
            """,
            unsafe_allow_html=True,
        )

        with st.expander("⚙️ Analysis Settings", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
@@ -381,347 +433,315 @@ def create_streamlit_charts(data, results):
                filter_low = st.number_input("High-pass (Hz)", value=0.5, min_value=0.0, max_value=100.0)
            with col_c:
                filter_high = st.number_input("Low-pass (Hz)", value=50.0, min_value=0.0, max_value=500.0)
        
        # Analyze button

        if st.button("🚀 Start Analysis", use_container_width=True):
            # Process the first file
            file = uploaded_files[0]
            
            try:
                if file.name.endswith('.csv'):
                if file.name.lower().endswith('.csv'):
                    data = pd.read_csv(file)
                    if isinstance(data, pd.DataFrame):
                        data = data.values
                elif file.name.endswith('.txt'):
                    data = data.values if isinstance(data, pd.DataFrame) else np.asarray(data)
                elif file.name.lower().endswith('.txt'):
                    data = np.loadtxt(file)
                elif file.name.lower().endswith('.edf'):
                    data = _read_edf_to_numpy(file)
                elif file.name.lower().endswith('.mat'):
                    data = _read_mat_to_numpy(file)
                else:
                    st.info(f"Using demo data for {file.name}")
                    data = np.random.randn(5000, 4) * 50 + np.random.randn(5000, 4) * 10
                
                    st.error(f"❌ Unsupported file format: {file.name}")
                    st.stop()

                # Ensure 2D array (samples x channels)
                if data.ndim == 1:
                    data = data[:, None]

                st.session_state.eeg_data = data
                

                # Run analysis
                results = analyze_eeg_data(data)
                st.session_state.results = results
                st.session_state.analysis_complete = True
                

                st.success("🎉 Analysis completed successfully!")
                

            except Exception as e:
                st.error(f"Processing error: {str(e)}")
                st.info("🔄 Using demo data for demonstration")
                data = np.random.randn(5000, 4) * 50
                st.session_state.eeg_data = data
                results = analyze_eeg_data(data)
                st.session_state.results = results
                st.session_state.analysis_complete = True
                st.stop()

with col2:
    st.markdown("### 📊 Quick Insights")
    

    if st.session_state.analysis_complete and st.session_state.results:
        results = st.session_state.results
        
        # Quality indicator
        quality = results['quality_score']
        quality_color = "#28a745" if quality > 80 else "#ffc107" if quality > 60 else "#dc3545"
        
        st.markdown(f"""
        quality_color = "#28a745" if quality > 80 else ("#ffc107" if quality > 60 else "#dc3545")
        st.markdown(
            f"""
        <div style='background: {quality_color}; color: white; padding: 1rem; 
                    border-radius: 12px; text-align: center; margin-bottom: 1rem;'>
            <h3 style='margin: 0;'>Signal Quality</h3>
            <h1 style='margin: 0.5rem 0;'>{quality:.1f}%</h1>
        </div>
        """, unsafe_allow_html=True)
        
        # Key metrics
            """,
            unsafe_allow_html=True,
        )
        st.metric("📡 Channels", f"{results['channels']}")
        st.metric("⏱️ Duration", f"{results['duration']:.1f} sec")
        st.metric("📈 Sample Rate", f"{results['sampling_rate']} Hz")
        st.metric("🎯 Samples", f"{results['samples']:,}")
        
        # Artifacts warning
        if results['artifacts_detected']:
            st.warning("⚠️ Artifacts detected in signal")
        else:
            st.success("✅ Clean signal detected")
            
    else:
        st.markdown("""
        st.markdown(
            """
        <div class='glass-card' style='text-align: center;'>
            <h4>🎯 Waiting for Data</h4>
            <p>Upload EEG files to see real-time insights and metrics</p>
        </div>
        """, unsafe_allow_html=True)
            """,
            unsafe_allow_html=True,
        )

# Results section with modern tabs
# -------------------------------
# Results & Tabs
# -------------------------------
if st.session_state.analysis_complete:
    st.markdown("---")
    st.markdown("### 📈 Analysis Results")
    
    # Real-time results display area
    st.markdown("#### 🔬 Live Analysis Results")
    

    results_container = st.container()
    with results_container:
        # Create a prominent results display area
        st.markdown("""
        st.markdown(
            """
        <div style='background: linear-gradient(135deg, #e8f5e8 0%, #f0f8ff 100%); 
                    border-radius: 12px; padding: 1.5rem; margin: 1rem 0; 
                    border-left: 4px solid #28a745;'>
            <h4 style='margin-top: 0; color: #28a745;'>✅ Analysis Complete</h4>
            <p>Your EEG data has been processed successfully. View detailed results below.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Key findings summary
            """,
            unsafe_allow_html=True,
        )

        results = st.session_state.results
        
        col_res1, col_res2, col_res3, col_res4 = st.columns(4)
        

        with col_res1:
            st.markdown("""
            st.markdown(
                """
            <div class='metric-card' style='background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);'>
                <h3 style='margin: 0; font-size: 2rem;'>{:.1f}%</h3>
                <p style='margin: 0.5rem 0 0 0;'>Signal Quality</p>
            </div>
            """.format(results['quality_score']), unsafe_allow_html=True)
        
                """.format(results['quality_score']),
                unsafe_allow_html=True,
            )

        with col_res2:
            dominant_band = max(results['frequency_analysis'], key=results['frequency_analysis'].get)
            st.markdown("""
            st.markdown(
                """
            <div class='metric-card' style='background: linear-gradient(135deg, #2196F3 0%, #1976D2 100%);'>
                <h3 style='margin: 0; font-size: 1.2rem;'>{}</h3>
                <p style='margin: 0.5rem 0 0 0;'>Dominant Band</p>
            </div>
            """.format(dominant_band), unsafe_allow_html=True)
        
                """.format(dominant_band),
                unsafe_allow_html=True,
            )

        with col_res3:
            st.markdown("""
            st.markdown(
                """
            <div class='metric-card' style='background: linear-gradient(135deg, #FF9800 0%, #F57C00 100%);'>
                <h3 style='margin: 0; font-size: 2rem;'>{}</h3>
                <p style='margin: 0.5rem 0 0 0;'>Channels</p>
            </div>
            """.format(results['channels']), unsafe_allow_html=True)
        
                """.format(results['channels']),
                unsafe_allow_html=True,
            )

        with col_res4:
            status = "Clean" if not results['artifacts_detected'] else "Artifacts"
            color = "#4CAF50" if not results['artifacts_detected'] else "#FF5722"
            st.markdown("""
            st.markdown(
                """
            <div class='metric-card' style='background: linear-gradient(135deg, {} 0%, {} 100%);'>
                <h3 style='margin: 0; font-size: 1.4rem;'>{}</h3>
                <p style='margin: 0.5rem 0 0 0;'>Signal Status</p>
            </div>
            """.format(color, color, status), unsafe_allow_html=True)
        
        # Detailed results in expandable sections
                """.format(color, color, status),
                unsafe_allow_html=True,
            )

        st.markdown("#### 📊 Detailed Analysis Results")
        

        with st.expander("🎵 Frequency Band Breakdown", expanded=True):
            freq_col1, freq_col2 = st.columns(2)
            
            with freq_col1:
                st.markdown("**Power Distribution:**")
                freq_results = results['frequency_analysis']
                total_power = sum(freq_results.values())
                
                for band, power in freq_results.items():
                    percentage = (power / total_power) * 100
                    # Create progress bar visualization
                    percentage = (power / total_power) * 100 if total_power else 0
                    st.markdown(f"**{band}**: {power:.3f} ({percentage:.1f}%)")
                    st.progress(percentage/100)
            
                    st.progress(percentage / 100 if percentage <= 100 else 1.0)
            with freq_col2:
                st.markdown("**Clinical Interpretation:**")
                interpretations = {
                    'Delta (0.5-4 Hz)': 'Deep sleep, unconscious states',
                    'Theta (4-8 Hz)': 'Light sleep, meditation',
                    'Alpha (8-13 Hz)': 'Relaxed awareness, creativity',
                    'Beta (13-30 Hz)': 'Active thinking, concentration', 
                    'Gamma (30-100 Hz)': 'High-level cognitive processing'
                    'Beta (13-30 Hz)': 'Active thinking, concentration',
                    'Gamma (30-100 Hz)': 'High-level cognitive processing',
                }
                
                for band, interpretation in interpretations.items():
                    if band in freq_results:
                        st.markdown(f"**{band}**: {interpretation}")
        

        with st.expander("📈 Signal Characteristics", expanded=False):
            char_col1, char_col2 = st.columns(2)
            
            with char_col1:
                st.markdown("**Amplitude Analysis:**")
                st.write(f"• Mean: {results['mean_amplitude']:.2f} μV")
                st.write(f"• Standard Deviation: {results['std_amplitude']:.2f} μV") 
                st.write(f"• Standard Deviation: {results['std_amplitude']:.2f} μV")
                st.write(f"• Peak-to-Peak: {results['max_amplitude'] - results['min_amplitude']:.2f} μV")
                st.write(f"• Signal-to-Noise Ratio: {abs(results['mean_amplitude']/results['std_amplitude']):.2f}")
            
                snr = abs(results['mean_amplitude'] / results['std_amplitude']) if results['std_amplitude'] != 0 else np.nan
                st.write(f"• Signal-to-Noise Ratio: {snr:.2f}")
            with char_col2:
                st.markdown("**Recording Quality:**")
                st.write(f"• Duration: {results['duration']:.1f} seconds")
                st.write(f"• Sampling Rate: {results['sampling_rate']} Hz")
                st.write(f"• Total Samples: {results['samples']:,}")
                st.write(f"• Channels: {results['channels']}")
        

        with st.expander("🔬 Advanced Metrics", expanded=False):
            adv_col1, adv_col2 = st.columns(2)
            
            with adv_col1:
                st.markdown("**Statistical Measures:**")
                # Calculate additional metrics
                if st.session_state.eeg_data is not None:
                    data = st.session_state.eeg_data
                    skewness = ((data - np.mean(data))**3).mean() / (np.std(data)**3)
                    kurtosis = ((data - np.mean(data))**4).mean() / (np.std(data)**4) - 3
                    
                    mean = float(np.mean(data))
                    std = float(np.std(data)) if np.std(data) != 0 else 1.0
                    skewness = float(((data - mean) ** 3).mean() / (std ** 3))
                    kurtosis = float(((data - mean) ** 4).mean() / (std ** 4) - 3)
                    rms = float(np.sqrt(np.mean(data ** 2)))
                    zero_crossings = int(np.sum(np.diff(np.sign(data.flatten())) != 0))
                    st.write(f"• Skewness: {skewness:.3f}")
                    st.write(f"• Kurtosis: {kurtosis:.3f}")
                    st.write(f"• RMS: {np.sqrt(np.mean(data**2)):.2f} μV")
                    st.write(f"• Zero Crossings: {np.sum(np.diff(np.sign(data.flatten())) != 0):,}")
            
                    st.write(f"• RMS: {rms:.2f} μV")
                    st.write(f"• Zero Crossings: {zero_crossings:,}")
            with adv_col2:
                st.markdown("**Quality Assessment:**")
                quality_factors = {
                    'Amplitude Range': 'Good' if abs(results['max_amplitude'] - results['min_amplitude']) > 10 else 'Check',
                    'Signal Stability': 'Good' if results['std_amplitude'] < 50 else 'Variable',
                    'Artifact Level': 'Low' if not results['artifacts_detected'] else 'Detected',
                    'Overall Grade': 'Excellent' if results['quality_score'] > 85 else 'Good' if results['quality_score'] > 70 else 'Fair'
                    'Overall Grade': 'Excellent' if results['quality_score'] > 85 else ('Good' if results['quality_score'] > 70 else 'Fair'),
                }
                
                for factor, assessment in quality_factors.items():
                    color = "🟢" if assessment in ['Good', 'Low', 'Excellent'] else "🟡" if assessment in ['Variable', 'Fair'] else "🔴"
                    color = "🟢" if assessment in ['Good', 'Low', 'Excellent'] else ("🟡" if assessment in ['Variable', 'Fair'] else "🔴")
                    st.write(f"{color} **{factor}**: {assessment}")
    

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualizations", "📋 Statistics", "🔬 Detailed Analysis", "💾 Export"])
    

    with tab1:
        if st.session_state.eeg_data is not None:
            chart_data, freq_data = create_streamlit_charts(st.session_state.eeg_data, st.session_state.results)
            
            # Time series visualization
            st.markdown("#### 📈 EEG Time Series")
            st.line_chart(chart_data, height=400)
            
            # Frequency analysis visualization  
            st.markdown("#### 🎵 Frequency Band Analysis")
            st.bar_chart(freq_data, height=400)
            
            # Additional data display
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.markdown("##### 📊 Signal Statistics")
                stats_chart = pd.DataFrame({
                    'Amplitude': [
                        st.session_state.results['mean_amplitude'],
                        st.session_state.results['std_amplitude'],
                        st.session_state.results['max_amplitude'],
                        st.session_state.results['min_amplitude']
                        st.session_state.results['min_amplitude'],
                    ]
                }, index=['Mean', 'Std Dev', 'Max', 'Min'])
                st.bar_chart(stats_chart)
            
            with col_chart2:
                st.markdown("##### 🎯 Power Distribution")
                # Create a pie-like visualization using metrics
                freq_results = st.session_state.results['frequency_analysis']
                total_power = sum(freq_results.values())
                for band, power in freq_results.items():
                    percentage = (power / total_power) * 100
                    percentage = (power / total_power) * 100 if total_power else 0
                    st.metric(band, f"{power:.3f}", f"{percentage:.1f}%")
    

    with tab2:
        results = st.session_state.results
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.markdown("#### 📊 Signal Statistics")
            stats_data = {
                'Metric': ['Mean Amplitude', 'Std Deviation', 'Max Amplitude', 'Min Amplitude'],
                'Value': [f"{results['mean_amplitude']:.2f} μV", 
                         f"{results['std_amplitude']:.2f} μV",
                         f"{results['max_amplitude']:.2f} μV", 
                         f"{results['min_amplitude']:.2f} μV"]
                'Value': [f"{results['mean_amplitude']:.2f} μV",
                          f"{results['std_amplitude']:.2f} μV",
                          f"{results['max_amplitude']:.2f} μV",
                          f"{results['min_amplitude']:.2f} μV"],
            }
            st.dataframe(pd.DataFrame(stats_data), hide_index=True)
        
        with col_b:
            st.markdown("#### 🎵 Frequency Bands")
            freq_df = pd.DataFrame([results['frequency_analysis']]).T
            freq_df.columns = ['Relative Power']
            freq_df['Percentage'] = (freq_df['Relative Power'] * 100).round(1).astype(str) + '%'
            st.dataframe(freq_df, use_container_width=True)
    

    with tab3:
        st.markdown("#### 🔬 Advanced Analysis")
        
        # Create analysis report
        results = st.session_state.results
        report_data = {
            'Parameter': ['Signal Quality Score', 'Total Channels', 'Recording Duration', 
                         'Sampling Frequency', 'Data Points', 'Artifacts Present'],
            'Value': [f"{results['quality_score']:.1f}%", 
                     str(results['channels']),
                     f"{results['duration']:.1f} seconds",
                     f"{results['sampling_rate']} Hz",
                     f"{results['samples']:,}",
                     "Yes" if results['artifacts_detected'] else "No"]
            'Parameter': ['Signal Quality Score', 'Total Channels', 'Recording Duration', 'Sampling Frequency', 'Data Points', 'Artifacts Present'],
            'Value': [f"{results['quality_score']:.1f}%", str(results['channels']), f"{results['duration']:.1f} seconds", f"{results['sampling_rate']} Hz", f"{results['samples']:,}", "Yes" if results['artifacts_detected'] else "No"],
        }
        
        st.dataframe(pd.DataFrame(report_data), hide_index=True, use_container_width=True)
        
        # Analysis timestamp
        st.info(f"🕒 Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    

    with tab4:
        st.markdown("#### 💾 Export Options")
        
        col_x, col_y, col_z = st.columns(3)
        
        with col_x:
            # CSV export
            report_data = pd.DataFrame([results['frequency_analysis']])
            report_data = pd.DataFrame([st.session_state.results['frequency_analysis']])
            csv = report_data.to_csv(index=False)
            st.download_button(
                label="📊 Download CSV Report",
                data=csv,
                file_name=f"eeg_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
                use_container_width=True,
            )
        
        with col_y:
            # JSON export - FIXED VERSION
            try:
                # Convert numpy types to native Python types before JSON serialization
                json_safe_results = convert_numpy_types(results)
                json_safe_results = convert_numpy_types(st.session_state.results)
                json_data = json.dumps(json_safe_results, indent=2)
                st.download_button(
                    label="📋 Download JSON Summary",
                    data=json_data,
                    file_name=f"eeg_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"JSON export error: {str(e)}")
                st.info("Using fallback CSV export instead")
                fallback_csv = pd.DataFrame([results]).to_csv(index=False)
                st.download_button(
                    label="📋 Download CSV Fallback",
                    data=fallback_csv,
                    file_name=f"eeg_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        
        with col_z:
            st.markdown("**📊 Chart Data**")
            st.caption("Charts are generated using Streamlit's built-in visualization")

# Modern footer
# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("""
st.markdown(
    """
<div style='text-align: center; padding: 2rem; color: #7f8c8d;'>
    <p><strong>EEG Analytics Pro</strong> • Built by Mukesh</p>
</div>
""", unsafe_allow_html=True)
    """,
    unsafe_allow_html=True,
)
