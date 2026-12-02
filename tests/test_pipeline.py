import unittest

import numpy as np

from src.evaluation import evaluate_clustering
from src.features import create_feature_matrix, extract_seismic_attributes
from src.models import fit_feature_scaler
from src.preprocessing import build_sample, segment_seismic_data, split_trace_groups, valid_signal_mask


class IdentityScaler:
    def transform(self, matrix):
        return matrix


class SignModel:
    def predict(self, matrix):
        return (matrix[:, 0] >= 0).astype(np.int16)


class TracePipelineTests(unittest.TestCase):
    def setUp(self):
        self.data = np.array(
            [[[0, 0, -1, 0, 2, 0]], [[0, 0, 0, 0, 0, 0]], [[0, 1, -1, 0, 0, 0]]],
            dtype=np.float32,
        )
        self.feature_names = ["Amplitude", "Envelope", "Seno da fase", "Cosseno da fase"]

    def test_group_split_keeps_nonadjacent_repeats_together(self):
        groups = [0, 1, 0, 2, 2, 3, 3, 4, 4]
        splits = split_trace_groups(groups, 0.35, 0.30)
        np.testing.assert_array_equal(np.concatenate(splits), np.arange(len(groups)))
        observed = [set(np.asarray(groups)[split]) for split in splits]
        self.assertEqual(sum(map(len, observed)), len(set(groups)))

    def test_group_split_requires_three_independent_blocks(self):
        with self.assertRaises(ValueError):
            split_trace_groups([1, 2, 1, 3, 3])

    def test_mask_keeps_interior_zeros_and_discards_muted_margins(self):
        expected = [[0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0]]
        np.testing.assert_array_equal(valid_signal_mask(self.data)[:, 0], expected)

    def test_sampling_and_segmentation_agree_across_batches(self):
        wanted = np.array([0, 0, 1, 1, 0, 0], dtype=bool)
        sample = build_sample(
            self.data, [2, 0, 1], 4, 20, feature_names=self.feature_names,
            time_mask=wanted, trace_batch_size=1,
        )
        same = build_sample(
            self.data, [2, 0, 1], 4, 20, feature_names=self.feature_names,
            time_mask=wanted, trace_batch_size=2,
        )
        np.testing.assert_array_equal(sample, same)
        self.assertEqual(sample.shape, (3, 4))
        np.testing.assert_allclose(np.sum(sample[:, 2:] ** 2, axis=1), 1, atol=1e-6)
        labels = segment_seismic_data(
            self.data, 4, SignModel(), IdentityScaler(), self.feature_names, trace_batch_size=1
        )
        np.testing.assert_array_equal(labels.ravel() >= 0, valid_signal_mask(self.data).ravel())
        sampled_labels = SignModel().predict(sample)
        np.testing.assert_array_equal(
            np.sort(sampled_labels), np.sort(labels[..., wanted][labels[..., wanted] >= 0])
        )

    def test_unmasked_mode_reproduces_envelope_filter(self):
        features = extract_seismic_attributes(self.data, 4, normalize=True)
        expected = features["Envelope"] > 0
        labels = segment_seismic_data(
            self.data, 4, SignModel(), IdentityScaler(), self.feature_names,
            mask_margins=False,
        )
        np.testing.assert_array_equal(labels >= 0, expected)
        self.assertTrue(np.any(expected & ~valid_signal_mask(self.data)))

    def test_selected_features_match_full_extraction(self):
        full = extract_seismic_attributes(self.data, 4, normalize=True)
        selected = extract_seismic_attributes(
            self.data, 4, normalize=True, selected_features=self.feature_names
        )
        self.assertNotIn("RMS", selected)
        np.testing.assert_array_equal(
            create_feature_matrix(full, self.feature_names),
            create_feature_matrix(selected, self.feature_names),
        )

    def test_shared_phase_scale_preserves_angular_distance(self):
        phases = np.array([-np.pi + 0.001, np.pi - 0.001, 0.2, 0.3, 1.0])
        matrix = np.column_stack([np.arange(5), np.arange(5), np.sin(phases), np.cos(phases)])
        scaler = fit_feature_scaler(matrix, self.feature_names)
        self.assertEqual(scaler.scale_[2], scaler.scale_[3])
        values = scaler.transform(matrix)
        self.assertLess(np.linalg.norm(values[0, 2:] - values[1, 2:]), 0.01)

    def test_clustering_metrics_guard_degenerate_partitions(self):
        matrix = np.ones((3, 2))
        scores = evaluate_clustering(matrix, [0, 0, 0])
        self.assertEqual(scores["Clusters encontrados"], 1)
        self.assertTrue(np.isnan(scores["Silhouette"]))
        with self.assertRaises(ValueError):
            evaluate_clustering(matrix, [0, 1])


if __name__ == "__main__":
    unittest.main()
