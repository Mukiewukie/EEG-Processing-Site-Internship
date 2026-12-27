"""Verify processing math against the untouched pre-refactor implementation."""

import ast
from pathlib import Path
from typing import Dict
import unittest

import numpy as np
from matplotlib import mlab

from eeg_app.processing import augmentation, spectral


BASELINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "pre-refactor-2026-12-26"
    / "models.py"
)
TREE = ast.parse(BASELINE_PATH.read_text())
FUNCTIONS = {
    node.name: node for node in TREE.body if isinstance(node, ast.FunctionDef)
}
BASELINE = {"np": np, "mlab": mlab, "Dict": Dict}
for name in [
    "band_power_from_fft",
    "compute_spectrogram",
    "spectrogram_image",
    "make_spectrogram_batch",
    "add_gaussian_noise",
    "time_shift",
    "random_crop",
]:
    node = FUNCTIONS[name]
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(BASELINE_PATH), "exec"), BASELINE)


class ProcessingRegressionTests(unittest.TestCase):
    def test_band_power_matches_baseline(self):
        time = np.arange(512, dtype=np.float64) / 250
        signal = np.column_stack([
            np.sin(2 * np.pi * 10 * time) + 0.1 * np.sin(2 * np.pi * 3 * time),
            0.4 * np.sin(2 * np.pi * 18 * time),
        ])
        actual = spectral.band_power_from_fft(signal)
        expected = BASELINE["band_power_from_fft"](signal)
        self.assertEqual(list(actual), list(expected))
        np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=1e-12)

    def test_spectrogram_transforms_match_baseline(self):
        rng = np.random.RandomState(13)
        signal = rng.normal(size=(320, 3)).astype(np.float32)
        actual = spectral.compute_spectrogram(signal)
        expected = BASELINE["compute_spectrogram"](signal)
        for actual_array, expected_array in zip(actual, expected):
            np.testing.assert_allclose(actual_array, expected_array, rtol=1e-12, atol=1e-12)
        actual_image = spectral.spectrogram_image(signal[:, 0], size=64)
        expected_image = BASELINE["spectrogram_image"](signal[:, 0], size=64)
        np.testing.assert_allclose(actual_image, expected_image, rtol=1e-6, atol=1e-7)
        features = rng.normal(size=(4, 320 * 3)).astype(np.float32)
        actual_batch = spectral.make_spectrogram_batch(features, 320, 3)
        expected_batch = BASELINE["make_spectrogram_batch"](features, 320, 3)
        np.testing.assert_allclose(actual_batch, expected_batch, rtol=1e-6, atol=1e-7)

    def test_augmentations_match_baseline(self):
        values = np.arange(2 * 40 * 3, dtype=np.float32).reshape(2, 40, 3) / 100
        np.random.seed(9)
        expected_noise = BASELINE["add_gaussian_noise"](values, noise_level=0.02)
        np.random.seed(9)
        actual_noise = augmentation.add_gaussian_noise(values, noise_level=0.02)
        np.testing.assert_array_equal(actual_noise, expected_noise)
        np.random.seed(21)
        expected_shift = BASELINE["time_shift"](values, shift_max=3)
        np.random.seed(21)
        actual_shift = augmentation.time_shift(values, shift_max=3)
        np.testing.assert_array_equal(actual_shift, expected_shift)
        np.random.seed(31)
        expected_crop = BASELINE["random_crop"](values, crop_frac=0.95)
        np.random.seed(31)
        actual_crop = augmentation.random_crop(values, crop_frac=0.95)
        np.testing.assert_array_equal(actual_crop, expected_crop)

    def test_cnn_definitions_match_baseline_ast(self):
        current_tree = ast.parse(
            (BASELINE_PATH.parents[2] / "eeg_app/processing/models.py").read_text()
        )
        old_functions = {
            name: FUNCTIONS[name]
            for name in ("build_1d_cnn", "build_simple_2d_cnn")
        }
        new_functions = {
            node.name: node
            for node in current_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in old_functions
        }

        def without_docstring(function):
            clone = ast.fix_missing_locations(ast.parse(ast.unparse(function)).body[0])
            if clone.body and isinstance(clone.body[0], ast.Expr):
                value = clone.body[0].value
                if isinstance(value, (ast.Constant,)) and isinstance(value.value, str):
                    clone.body = clone.body[1:]
            return ast.dump(clone, include_attributes=False)

        for name, old_function in old_functions.items():
            self.assertEqual(without_docstring(old_function), without_docstring(new_functions[name]))


if __name__ == "__main__":
    unittest.main()
