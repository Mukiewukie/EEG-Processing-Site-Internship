"""Tests for dataset validation, splitting, balancing, and augmentation."""

import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from eeg_app.services.preprocessing import prepare_dataset


def fixture_table():
    rng = np.random.RandomState(42)
    labels = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 30)
    features = rng.normal(size=(len(labels), 32)).astype(np.float32)
    features += np.repeat(np.arange(3, dtype=np.float32), 30)[:, None]
    data = pd.DataFrame(features, columns=["f{}".format(i) for i in range(32)])
    data["label"] = labels
    return data


class PreprocessingTests(unittest.TestCase):
    def test_holdout_matches_original_stratified_split_without_resampling(self):
        data = fixture_table()
        encoded = LabelEncoder().fit_transform(data["label"])
        X_train, X_test, y_train, y_test = train_test_split(
            data.drop(columns=["label"]).to_numpy(dtype=np.float32),
            encoded,
            test_size=0.2,
            random_state=17,
            stratify=encoded,
        )
        scaler = StandardScaler().fit(X_train)
        prepared = prepare_dataset(
            data,
            test_size=0.2,
            random_seed=17,
            balance_method="none",
            use_augmentation=False,
        )
        np.testing.assert_array_equal(prepared["y_train"], y_train)
        np.testing.assert_array_equal(prepared["y_test"], y_test)
        np.testing.assert_allclose(prepared["X_test_scaled"], scaler.transform(X_test))

    def test_test_partition_is_unchanged_by_training_augmentation(self):
        data = fixture_table()
        original = prepare_dataset(
            data,
            test_size=0.2,
            random_seed=10,
            balance_method="none",
            use_augmentation=False,
        )
        augmented = prepare_dataset(
            data,
            test_size=0.2,
            random_seed=10,
            balance_method="none",
            use_augmentation=True,
            augment_times=2,
        )
        np.testing.assert_array_equal(original["y_test"], augmented["y_test"])
        np.testing.assert_array_equal(original["test_counts"], augmented["test_counts"])
        np.testing.assert_array_equal(original["X_test_raw"], augmented["X_test_raw"])
        np.testing.assert_allclose(
            augmented["X_test_scaled"], augmented["scaler"].transform(original["X_test_raw"])
        )
        self.assertEqual(len(augmented["y_train"]), 3 * len(original["y_train"]))

    def test_smote_changes_training_counts_not_test_counts(self):
        data = fixture_table()
        data.loc[data["label"] == "c", "label"] = "a"
        prepared = prepare_dataset(
            data,
            test_size=0.2,
            random_seed=19,
            balance_method="smote",
            use_augmentation=False,
        )
        self.assertEqual(len(set(prepared["train_counts_after"])), 1)
        self.assertNotEqual(
            tuple(prepared["train_counts_before"]), tuple(prepared["train_counts_after"])
        )
        self.assertEqual(int(prepared["test_counts"].sum()), len(prepared["y_test"]))

    def test_invalid_non_numeric_features_are_rejected(self):
        data = fixture_table()
        data["f0"] = "not numeric"
        with self.assertRaisesRegex(ValueError, "numeric"):
            prepare_dataset(data, use_augmentation=False)


if __name__ == "__main__":
    unittest.main()
