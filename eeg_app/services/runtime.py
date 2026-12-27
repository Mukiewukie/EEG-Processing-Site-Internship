"""Isolated checks for optional native runtimes used by model training."""

import subprocess
import sys
from typing import Optional


def check_tensorflow_runtime(timeout_seconds: int = 30) -> Optional[str]:
    """Return a readable diagnostic when TensorFlow cannot import.

    Some TensorFlow wheels abort the Python process in native code instead of
    raising an exception. Checking in a child process keeps that failure from
    terminating Streamlit's server process.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import tensorflow as tf; print(tf.__version__)"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return "TensorFlow did not finish initializing within {} seconds.".format(
            timeout_seconds
        )
    except OSError as exc:
        return "Could not start the TensorFlow check: {}".format(exc)
    if result.returncode == 0:
        return None
    details = (result.stderr or result.stdout or "No diagnostic was returned.").strip()
    return "TensorFlow import exited with code {}.\n{}".format(
        result.returncode, details[-2000:]
    )
