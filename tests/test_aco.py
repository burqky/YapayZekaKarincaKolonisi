"""
Karınca Kolonisi Algoritması (ACO) ve Muratpaşa veri seti birim testleri.

Çalıştırma:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np

from core.ant_algorithm import ACOConfig, AntColonyOptimizer, nearest_neighbor_baseline
from core.haversine import haversine_km
from core.matrix_utils import (
    build_fallback_matrices,
    build_route_summary_df,
    calculate_tour_metrics,
)
from data.coordinates import get_default_locations


class TestMuratpasaDataset(unittest.TestCase):
    def test_default_locations_count_and_depot(self) -> None:
        locations = get_default_locations()
        # 1 Kargo Merkezi (Depo) + 20 Mağaza = 21 nokta
        self.assertEqual(len(locations), 21)
        self.assertTrue(locations[0].is_depot)
        self.assertEqual(sum(1 for loc in locations if not loc.is_depot), 20)

    def test_muratpasa_bounding_box(self) -> None:
        locations = get_default_locations()
        for loc in locations:
            self.assertGreater(loc.lat, 36.80)
            self.assertLess(loc.lat, 36.95)
            self.assertGreater(loc.lng, 30.65)
            self.assertLess(loc.lng, 30.85)


class TestMatrixUtils(unittest.TestCase):
    def test_haversine_zero_for_same_point(self) -> None:
        self.assertAlmostEqual(haversine_km(36.89, 30.71, 36.89, 30.71), 0.0, places=6)

    def test_fallback_matrices_shape_and_diagonal(self) -> None:
        locations = get_default_locations()
        dist_m, dur_m = build_fallback_matrices(locations)
        self.assertEqual(dist_m.shape, (21, 21))
        self.assertEqual(dur_m.shape, (21, 21))
        np.testing.assert_array_equal(np.diag(dist_m), np.zeros(21))
        np.testing.assert_array_equal(np.diag(dur_m), np.zeros(21))
        self.assertTrue(np.all(dist_m >= 0))
        self.assertTrue(np.all(dur_m >= 0))


class TestAntColonyOptimizer(unittest.TestCase):
    def test_valid_closed_tour_on_muratpasa(self) -> None:
        locations = get_default_locations()
        dist_m, dur_m = build_fallback_matrices(locations)

        cfg = ACOConfig(
            num_ants=20,
            num_iterations=40,
            alpha=1.0,
            beta=3.0,
            evaporation_rate=0.45,
            seed=42,
        )
        result = AntColonyOptimizer(dist_m, cfg).run()

        # Depodan başlayıp 20 mağazayı birer kez gezip depoya dönmeli
        self.assertEqual(len(result.best_route), 22)
        self.assertEqual(result.best_route[0], 0)
        self.assertEqual(result.best_route[-1], 0)
        self.assertEqual(set(result.best_route[:-1]), set(range(21)))
        self.assertEqual(len(result.best_history), 40)

        # Global best geçmişi monoton azalan (veya sabit) olmalıdır
        for idx in range(1, len(result.best_history)):
            self.assertLessEqual(result.best_history[idx], result.best_history[idx - 1])

        total_km, total_min = calculate_tour_metrics(result.best_route, dist_m, dur_m)
        self.assertAlmostEqual(total_km, result.best_cost, places=2)
        self.assertGreater(total_min, 0.0)

        summary_df = build_route_summary_df(result.best_route, locations, dist_m, dur_m)
        self.assertEqual(len(summary_df), 22)

    def test_asymmetric_small_graph_optimal(self) -> None:
        # 0 -> 1 -> 2 -> 3 -> 0 yönünde toplam maliyet 4; tersi çok daha pahalı
        asymmetric_matrix = np.array(
            [
                [0.0, 1.0, 20.0, 20.0],
                [20.0, 0.0, 1.0, 20.0],
                [20.0, 20.0, 0.0, 1.0],
                [1.0, 20.0, 20.0, 0.0],
            ]
        )
        cfg = ACOConfig(num_ants=15, num_iterations=25, seed=7)
        result = AntColonyOptimizer(asymmetric_matrix, cfg).run()
        self.assertEqual(result.best_route, [0, 1, 2, 3, 0])
        self.assertAlmostEqual(result.best_cost, 4.0, places=4)

    def test_nearest_neighbor_baseline(self) -> None:
        locations = get_default_locations()
        dist_m, _ = build_fallback_matrices(locations)
        route, cost = nearest_neighbor_baseline(dist_m, start_index=0)
        self.assertEqual(len(route), 22)
        self.assertEqual(route[0], 0)
        self.assertEqual(route[-1], 0)
        self.assertGreater(cost, 0.0)

    def test_invalid_config_raises(self) -> None:
        matrix = np.array([[0.0, 2.0], [2.0, 0.0]])
        with self.assertRaises(ValueError):
            AntColonyOptimizer(matrix, ACOConfig(evaporation_rate=1.2))
        with self.assertRaises(ValueError):
            AntColonyOptimizer(matrix, ACOConfig(num_ants=0))


if __name__ == "__main__":
    unittest.main()
