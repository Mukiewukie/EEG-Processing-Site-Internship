"""Streamlit entry point for the EEG feature analysis application."""

import streamlit as st

st.set_page_config(
    page_title="EEG feature analysis",
    layout="wide",
    initial_sidebar_state="auto",
)

from eeg_app.app import run

run()
