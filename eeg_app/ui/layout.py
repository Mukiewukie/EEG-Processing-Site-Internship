"""Shared Streamlit shell and lightweight responsive styling."""

import streamlit as st

from eeg_app.config import DEFAULT_STATE, PAGE_NAMES


def initialize_state() -> None:
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_styles() -> None:
    st.markdown(
        """<style>
        .block-container { padding-top: 1.55rem; padding-bottom: 3rem; max-width: 1440px; }
        [data-testid="stSidebar"] { border-right: 1px solid #DCE2E5; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 { font-size: 1rem; }
        h1, h2, h3 { color: #1E2B33; letter-spacing: -0.02em; }
        h1 { font-size: clamp(1.65rem, 2vw, 2.05rem); }
        h2 { font-size: 1.35rem; }
        h3 { font-size: 1.05rem; }
        [data-testid="stMetric"] { border-top: 2px solid #315D70; padding-top: .7rem; }
        .eeg-note { color: #53636B; font-size: .92rem; line-height: 1.5; }
        button:focus-visible, input:focus-visible, [tabindex="0"]:focus-visible {
            outline: 3px solid #315D70 !important; outline-offset: 2px !important;
        }
        @media (max-width: 720px) {
          .block-container { padding: 1rem 1rem 2rem; }
          [data-testid="stMetricValue"] { font-size: 1.35rem; }
        }
        </style>""",
        unsafe_allow_html=True,
    )


def render_shell() -> str:
    initialize_state()
    apply_styles()
    with st.sidebar:
        st.markdown("## EEG / Workbench")
        st.caption("Feature classification")
        page = st.radio("Workflow", PAGE_NAMES, label_visibility="collapsed")
        st.divider()
        if st.session_state.prepared is None:
            st.caption("Dataset not prepared")
        else:
            prepared = st.session_state.prepared
            st.caption(
                "{} classes · {} test rows".format(
                    prepared["n_classes"], len(prepared["y_test"])
                )
            )
            st.caption(
                "Model trained" if st.session_state.model is not None else "Model not trained"
            )
    st.title("EEG feature analysis")
    st.caption("A supervised learning workspace for labeled feature tables.")
    st.divider()
    return page
