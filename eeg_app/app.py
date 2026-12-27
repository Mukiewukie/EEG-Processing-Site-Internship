"""Page routing for the EEG feature analysis application."""

from eeg_app.config import PAGE_NAMES
from eeg_app.ui.layout import render_shell


def run() -> None:
    page = render_shell()
    if page == PAGE_NAMES[0]:
        from eeg_app.pages.data import render
    elif page == PAGE_NAMES[1]:
        from eeg_app.pages.training import render
    elif page == PAGE_NAMES[2]:
        from eeg_app.pages.evaluation import render
    elif page == PAGE_NAMES[3]:
        from eeg_app.pages.diagnostics import render
    else:
        from eeg_app.pages.export import render
    render()
