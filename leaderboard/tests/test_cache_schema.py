"""The website projection preserves values, including recorded zeros and nulls."""

import unittest

from tools.cache_schema import dataset_payload, metric_payload, view_payload


class CacheSchemaTests(unittest.TestCase):
    def test_resource_projection_preserves_time_values_and_confidence_intervals(self):
        resources = {
            "fit_peak_memory": {"median_cost": 0},
            "fit_seconds": {"median_cost": 0.0, "status": "ok"},
            "prediction_peak_memory": {"median_cost": None},
            "prediction_seconds": {"median_cost": None, "status": "missing"},
            "workflow_peak_memory": {"median_cost": 1024},
            "workflow_seconds": {"median_cost": 2.5, "status": "ok"},
        }
        row = {"config_id": "supervised/gcn/default", "elo_rating": 1000.0,
               "elo_ci95_low": 980.3, "elo_ci95_high": 1010.4, "resources": resources}
        projected = view_payload([{"id": "scope", "leaderboard": [row]}])[0]["leaderboard"][0]
        self.assertEqual({key: value for key, value in projected.items() if key != "resources"},
                         {key: value for key, value in row.items() if key != "resources"})
        self.assertEqual(projected["resources"], {
            "fit_seconds": resources["fit_seconds"],
            "prediction_seconds": resources["prediction_seconds"],
            "workflow_seconds": resources["workflow_seconds"],
        })
        self.assertIsInstance(projected["resources"]["fit_seconds"]["median_cost"], float)
        self.assertEqual(dataset_payload([row])[0], projected)
        self.assertEqual(len(resources), 6)

    def test_metric_details_keep_all_selected_metric_values(self):
        row = {"dataset": "cora", "config_id": "supervised/gcn/default", "metrics": {
            "primary": {"effective_score": 0.5},
            "accuracy": {"effective_score": 0.5, "observed_score": None},
            "cross_entropy": {"effective_score": 0.0, "required_indices": 5},
        }}
        projected = metric_payload([row])[0]
        self.assertEqual(projected, {**row, "metrics": {
            "accuracy": row["metrics"]["accuracy"],
            "cross_entropy": row["metrics"]["cross_entropy"],
        }})
        self.assertIsInstance(projected["metrics"]["cross_entropy"]["effective_score"], float)
        self.assertIn("primary", row["metrics"])


if __name__ == "__main__":
    unittest.main()
