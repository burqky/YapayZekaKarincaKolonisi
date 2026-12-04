"""
Mesafe matrisi yardımcı fonksiyonları, Haversine yedek (fallback) hesabı
ve rota özet tablosu oluşturucu.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from config import AVG_URBAN_SPEED_KMH, ROAD_DISTANCE_FALLBACK_FACTOR
from core.haversine import EARTH_RADIUS_KM, haversine_km
from data.coordinates import Location


def build_fallback_matrices(
    locations: Sequence[Location],
    road_factor: float = ROAD_DISTANCE_FALLBACK_FACTOR,
    avg_speed_kmh: float = AVG_URBAN_SPEED_KMH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Çevrimdışı (demo) mod için yaklaşık karayolu mesafe (km) ve süre (dk)
    matrislerini üretir.

    Kuş uçuşu Haversine mesafesi şehir içi yol katsayısı (`road_factor`) ile
    çarpılarak gerçekçi bir şehir içi sürüş tahmini elde edilir.
    """
    n = len(locations)
    dist_matrix = np.zeros((n, n), dtype=np.float64)
    dur_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            straight_km = haversine_km(
                locations[i].lat,
                locations[i].lng,
                locations[j].lat,
                locations[j].lng,
            )
            road_km = max(0.05, straight_km * road_factor)
            duration_min = (road_km / avg_speed_kmh) * 60.0
            dist_matrix[i, j] = round(road_km, 3)
            dur_matrix[i, j] = round(duration_min, 2)

    return dist_matrix, dur_matrix


def calculate_tour_metrics(
    route: Sequence[int],
    distance_matrix: np.ndarray,
    duration_matrix: np.ndarray,
) -> Tuple[float, float]:
    """Verilen kapalı turun toplam mesafe (km) ve toplam süre (dk) değerlerini döndürür."""
    total_km = 0.0
    total_min = 0.0
    for idx in range(len(route) - 1):
        u, v = route[idx], route[idx + 1]
        total_km += float(distance_matrix[u, v])
        total_min += float(duration_matrix[u, v])
    return round(total_km, 3), round(total_min, 2)


def build_route_summary_df(
    route: Sequence[int],
    locations: Sequence[Location],
    distance_matrix: np.ndarray,
    duration_matrix: np.ndarray,
) -> pd.DataFrame:
    """
    Optimize edilen rotanın adım adım durak özetini Pandas DataFrame olarak döndürür.

    Başlangıç noktasından başlayıp her mağazaya ulaşım mesafesi, süresi ve
    kümülatif toplamları içerir.
    """
    rows: List[dict] = []
    cumulative_km = 0.0
    cumulative_min = 0.0

    for step_idx, loc_idx in enumerate(route):
        loc = locations[loc_idx]
        if step_idx == 0:
            leg_km = 0.0
            leg_min = 0.0
            stop_label = "Başlangıç (Depo)"
        elif step_idx == len(route) - 1:
            prev_idx = route[step_idx - 1]
            leg_km = float(distance_matrix[prev_idx, loc_idx])
            leg_min = float(duration_matrix[prev_idx, loc_idx])
            stop_label = "Dönüş (Depo)"
        else:
            prev_idx = route[step_idx - 1]
            leg_km = float(distance_matrix[prev_idx, loc_idx])
            leg_min = float(duration_matrix[prev_idx, loc_idx])
            stop_label = f"{step_idx}. Mağaza"

        cumulative_km += leg_km
        cumulative_min += leg_min

        rows.append(
            {
                "Sıra": step_idx,
                "Durak Tipi": stop_label,
                "Mağaza / Nokta": loc.name,
                "Mahalle": loc.neighborhood,
                "Adres": loc.formatted_address or loc.address,
                "Önceki Duraktan Mesafe (km)": round(leg_km, 2),
                "Önceki Duraktan Süre (dk)": round(leg_min, 1),
                "Kümülatif Mesafe (km)": round(cumulative_km, 2),
                "Kümülatif Süre (dk)": round(cumulative_min, 1),
            }
        )

    return pd.DataFrame(rows)
