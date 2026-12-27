"""Small helpers for Streamlit controls that changed between releases."""

from inspect import signature

import streamlit as st


_PLOTLY_SIZE = (
    {"width": "stretch"}
    if "width" in signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)


def show_chart(figure) -> None:
    """Render a Plotly chart at the width of its parent container."""
    st.plotly_chart(figure, **_PLOTLY_SIZE)
