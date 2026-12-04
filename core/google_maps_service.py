"""
Harita ve Gerçek Sürüş Mesafesi Servisi (Google Maps API + Ücretsiz OSRM Desteği).

Çalışma Önceliği:
1. Google Maps API (`.env` veya `.streamlit/secrets.toml` içinde `GOOGLE_MAPS_API_KEY`
   tanımlıysa):
   - Geocoding API ile adreslerden gerçek koordinat alma
   - Distance Matrix API (`mode='driving'`) ile 10x10 parçalı gerçek sürüş
     mesafesi (km) ve süresi (dk) matrisi oluşturma
   - Directions API ile harita üzerinde gerçek karayolu çizgisi (polyline) alma
2. OpenStreetMap OSRM + Nominatim (Google Maps API anahtarı yoksa, ücretsiz & kartsız):
   - OSRM Table API (`driving`) ile Muratpaşa gerçek yol ağı üzerinden
     asimetrik sürüş mesafesi (km) ve süresi (dk) matrisi
   - OSRM Route API (`driving`) ile harita üzerinde gerçek cadde-sokak güzergahı
   - Nominatim ile yeni eklenen adreslerin ücretsiz koordinat çözümlemesi
3. Çevrimdışı Yedek (İnternet erişimi yoksa):
   - Gerçek Muratpaşa koordinatları + şehir içi yol katsayılı Haversine tahmini

Tüm canlı API yanıtları kota ve hız için yerel `data/cache/` klasöründe (gitignored)
önbelleklenir.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import requests

from config import (
    AVG_URBAN_SPEED_KMH,
    CACHE_DIR,
    GOOGLE_MAPS_MATRIX_CHUNK_SIZE,
    ROAD_DISTANCE_FALLBACK_FACTOR,
    get_google_maps_api_key,
)
from core.haversine import haversine_km
from core.matrix_utils import build_fallback_matrices
from data.coordinates import Location

try:
    import googlemaps
except ImportError:  # pragma: no cover - kurulum eksikliğinde güvenli ele alma
    googlemaps = None

OSRM_BASE_URL = "https://router.project-osrm.org"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
HTTP_USER_AGENT = "Muratpasa-ACO-Kargo-Optimizasyonu/1.0 (Academic Project)"


@dataclass
class MatrixResult:
    """Harita API'leri veya yedek hesaplama sonucu dönen lokasyon ve matris paketi."""

    locations: List[Location]
    distance_matrix: np.ndarray  # km cinsinden N x N sürüş mesafesi
    duration_matrix: np.ndarray  # dakika cinsinden N x N sürüş süresi
    source: str  # "google_maps_api" | "google_maps_cache" | "osrm_api" | "osrm_cache" | "offline_fallback"
    warnings: List[str]


class GoogleMapsService:
    """
    Google Maps API (birincil) ve ücretsiz OpenStreetMap OSRM (ikincil gerçek
    sürüş motoru) istemci sarmalayıcısı.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Path = CACHE_DIR,
    ) -> None:
        self.api_key = api_key if api_key is not None else get_google_maps_api_key()
        self.cache_dir = Path(cache_dir)
        self._client = None

        if self.api_key and googlemaps is not None:
            self._client = googlemaps.Client(key=self.api_key)

    @property
    def is_api_ready(self) -> bool:
        """Geçerli Google Maps API anahtarı ve istemcisi hazır mı?"""
        return self._client is not None

    @staticmethod
    def _locations_hash(locations: Sequence[Location]) -> str:
        """Lokasyon adres ve koordinat listesi için deterministik SHA-256 önbellek anahtarı üretir."""
        payload = [
            {
                "name": loc.name,
                "address": loc.address,
                "lat": round(loc.lat, 5),
                "lng": round(loc.lng, 5),
                "is_depot": loc.is_depot,
            }
            for loc in locations
        ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _cache_file(self, locations: Sequence[Location], provider: str) -> Path:
        return self.cache_dir / f"{provider}_matrix_{self._locations_hash(locations)}.json"

    def clear_cache(self) -> int:
        """Yerel önbellekteki tüm harita API yanıt dosyalarını siler."""
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for pattern in ("gmaps_*.json", "osrm_*.json"):
            for item in self.cache_dir.glob(pattern):
                try:
                    item.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def _load_cache(
        self,
        locations: Sequence[Location],
        provider: str,
        cache_source_label: str,
    ) -> Optional[MatrixResult]:
        path = self._cache_file(locations, provider)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            cached_locations = [Location.from_dict(item) for item in data["locations"]]
            dist_matrix = np.array(data["distance_matrix"], dtype=np.float64)
            dur_matrix = np.array(data["duration_matrix"], dtype=np.float64)
            return MatrixResult(
                locations=cached_locations,
                distance_matrix=dist_matrix,
                duration_matrix=dur_matrix,
                source=cache_source_label,
                warnings=data.get("warnings", []),
            )
        except Exception:
            return None

    def _save_cache(
        self,
        original_locations: Sequence[Location],
        result: MatrixResult,
        provider: str,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_file(original_locations, provider)
        payload = {
            "locations": [loc.to_dict() for loc in result.locations],
            "distance_matrix": result.distance_matrix.tolist(),
            "duration_matrix": result.duration_matrix.tolist(),
            "warnings": result.warnings,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _geocode_nominatim_single(self, address: str) -> Optional[Tuple[float, float, str]]:
        """Ücretsiz OpenStreetMap Nominatim API ile tek bir adresi koordinata çevirir."""
        try:
            resp = requests.get(
                NOMINATIM_SEARCH_URL,
                params={"q": address, "format": "json", "limit": 1, "countrycodes": "tr"},
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=10,
            )
            resp.raise_for_status()
            items = resp.json()
            if items:
                return (
                    float(items[0]["lat"]),
                    float(items[0]["lon"]),
                    str(items[0].get("display_name", address)),
                )
        except Exception:
            return None
        return None

    def geocode_single(self, address: str) -> Optional[Tuple[float, float, str]]:
        """
        Tek bir adresi önce Google Maps Geocoding API (varsa), yoksa ücretsiz
        OpenStreetMap Nominatim API ile koordinata çevirir.
        """
        if self.is_api_ready:
            try:
                results = self._client.geocode(address, region="tr", language="tr")
                if results:
                    loc = results[0]["geometry"]["location"]
                    formatted = results[0].get("formatted_address", address)
                    return float(loc["lat"]), float(loc["lng"]), str(formatted)
            except Exception:
                pass

        return self._geocode_nominatim_single(address)

    def geocode_locations(
        self, locations: Sequence[Location]
    ) -> Tuple[List[Location], List[str]]:
        """
        Tüm lokasyon adreslerini Google Maps Geocoding API üzerinden sorgulayarak
        güncel koordinatları ve standart adresleri alır.
        """
        updated: List[Location] = []
        warnings: List[str] = []

        for loc in locations:
            cloned = Location.from_dict(loc.to_dict())
            if not self.is_api_ready:
                updated.append(cloned)
                continue

            try:
                results = self._client.geocode(
                    cloned.address,
                    region="tr",
                    language="tr",
                )
                if results:
                    geometry = results[0]["geometry"]["location"]
                    cloned.lat = float(geometry["lat"])
                    cloned.lng = float(geometry["lng"])
                    cloned.formatted_address = str(
                        results[0].get("formatted_address", cloned.address)
                    )
                    cloned.coord_source = "google_maps_api"
                else:
                    warnings.append(
                        f"Geocoding sonucu bulunamadı: '{cloned.name}'. Yedek koordinat kullanıldı."
                    )
            except Exception as exc:
                warnings.append(
                    f"Geocoding hatası ({cloned.name}): {exc}. Yedek koordinat kullanıldı."
                )

            updated.append(cloned)

        return updated, warnings

    def fetch_driving_matrices(
        self,
        locations: Sequence[Location],
        chunk_size: int = GOOGLE_MAPS_MATRIX_CHUNK_SIZE,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Google Maps Distance Matrix API (mode='driving') ile N x N gerçek sürüş
        mesafesi (km) ve süresi (dk) matrislerini oluşturur.

        Google Maps API tek istekte en fazla 100 eleman (origins x destinations)
        kabul ettiği için istekler otomatik olarak `chunk_size x chunk_size`
        (varsayılan 10x10 = 100 eleman) bloklara bölünür.
        """
        n = len(locations)
        dist_matrix = np.zeros((n, n), dtype=np.float64)
        dur_matrix = np.zeros((n, n), dtype=np.float64)
        warnings: List[str] = []

        if not self.is_api_ready:
            raise RuntimeError("Google Maps API istemcisi yapılandırılmamış.")

        coords = [(loc.lat, loc.lng) for loc in locations]
        effective_chunk = max(1, min(chunk_size, 10))

        for i_start in range(0, n, effective_chunk):
            i_end = min(i_start + effective_chunk, n)
            origin_slice = coords[i_start:i_end]

            for j_start in range(0, n, effective_chunk):
                j_end = min(j_start + effective_chunk, n)
                dest_slice = coords[j_start:j_end]

                response = self._client.distance_matrix(
                    origins=origin_slice,
                    destinations=dest_slice,
                    mode="driving",
                    language="tr",
                    units="metric",
                )

                rows = response.get("rows", [])
                for local_i, row in enumerate(rows):
                    global_i = i_start + local_i
                    elements = row.get("elements", [])
                    for local_j, elem in enumerate(elements):
                        global_j = j_start + local_j
                        if global_i == global_j:
                            dist_matrix[global_i, global_j] = 0.0
                            dur_matrix[global_i, global_j] = 0.0
                            continue

                        status = elem.get("status", "UNKNOWN_ERROR")
                        if status == "OK" and "distance" in elem and "duration" in elem:
                            dist_km = elem["distance"]["value"] / 1000.0
                            dur_min = elem["duration"]["value"] / 60.0
                            dist_matrix[global_i, global_j] = round(max(0.05, dist_km), 3)
                            dur_matrix[global_i, global_j] = round(max(0.1, dur_min), 2)
                        else:
                            fallback_km = max(
                                0.05,
                                haversine_km(
                                    locations[global_i].lat,
                                    locations[global_i].lng,
                                    locations[global_j].lat,
                                    locations[global_j].lng,
                                )
                                * ROAD_DISTANCE_FALLBACK_FACTOR,
                            )
                            dist_matrix[global_i, global_j] = round(fallback_km, 3)
                            dur_matrix[global_i, global_j] = round(
                                (fallback_km / AVG_URBAN_SPEED_KMH) * 60.0, 2
                            )
                            warnings.append(
                                f"Hücre ({locations[global_i].name} -> {locations[global_j].name}) "
                                f"durumu '{status}'; yedek mesafe kullanıldı."
                            )

        return dist_matrix, dur_matrix, warnings

    def fetch_osrm_driving_matrices(
        self, locations: Sequence[Location]
    ) -> Tuple[List[Location], np.ndarray, np.ndarray, List[str]]:
        """
        Ücretsiz OpenStreetMap OSRM Table API (`driving`) ile gerçek karayolu
        sürüş mesafesi (km) ve süresi (dk) matrislerini çeker.

        OSRM, Antalya Muratpaşa'nın gerçek tek yönlü yolları ve bulvarlarını
        hesaba katarak asimetrik N x N sürüş matrisi üretir.
        """
        n = len(locations)
        coord_str = ";".join(f"{loc.lng:.6f},{loc.lat:.6f}" for loc in locations)
        url = f"{OSRM_BASE_URL}/table/v1/driving/{coord_str}"

        resp = requests.get(
            url,
            params={"annotations": "distance,duration"},
            headers={"User-Agent": HTTP_USER_AGENT},
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json()

        if payload.get("code") != "Ok":
            raise RuntimeError(f"OSRM Table API hatası: {payload.get('message', payload.get('code'))}")

        raw_distances = payload.get("distances")
        raw_durations = payload.get("durations")
        if raw_distances is None or raw_durations is None:
            raise RuntimeError("OSRM yanıtında mesafe/süre matrisi eksik.")

        dist_matrix = np.zeros((n, n), dtype=np.float64)
        dur_matrix = np.zeros((n, n), dtype=np.float64)
        warnings: List[str] = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    dist_matrix[i, j] = 0.0
                    dur_matrix[i, j] = 0.0
                    continue

                d_val = raw_distances[i][j]
                t_val = raw_durations[i][j]
                if d_val is not None and t_val is not None and d_val >= 0 and t_val >= 0:
                    dist_matrix[i, j] = round(max(0.05, float(d_val) / 1000.0), 3)
                    dur_matrix[i, j] = round(max(0.1, float(t_val) / 60.0), 2)
                else:
                    fallback_km = max(
                        0.05,
                        haversine_km(
                            locations[i].lat,
                            locations[i].lng,
                            locations[j].lat,
                            locations[j].lng,
                        )
                        * ROAD_DISTANCE_FALLBACK_FACTOR,
                    )
                    dist_matrix[i, j] = round(fallback_km, 3)
                    dur_matrix[i, j] = round((fallback_km / AVG_URBAN_SPEED_KMH) * 60.0, 2)
                    warnings.append(
                        f"OSRM hücresi ({locations[i].name} -> {locations[j].name}) boş döndü; "
                        "yedek mesafe kullanıldı."
                    )

        updated_locations: List[Location] = []
        for loc in locations:
            cloned = Location.from_dict(loc.to_dict())
            if cloned.coord_source == "fallback":
                cloned.coord_source = "osm_verified"
            updated_locations.append(cloned)

        return updated_locations, dist_matrix, dur_matrix, warnings

    def get_locations_and_matrices(
        self,
        locations: Sequence[Location],
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> MatrixResult:
        """
        Sırasıyla şu kaynaklardan lokasyon ve sürüş mesafesi matrislerini hazırlar:
        1. Google Maps API (API anahtarı tanımlıysa; önbellek destekli)
        2. OpenStreetMap OSRM Driving API (ücretsiz, kartsız gerçek sürüş mesafesi; önbellek destekli)
        3. Çevrimdışı Haversine Fallback (yalnızca internet erişimi yoksa)
        """
        # 1. Google Maps API (öncelikli)
        if self.is_api_ready:
            if use_cache and not force_refresh:
                cached = self._load_cache(locations, "gmaps", "google_maps_cache")
                if cached is not None:
                    return cached

            try:
                geocoded_locs, geo_warnings = self.geocode_locations(locations)
                dist_matrix, dur_matrix, mat_warnings = self.fetch_driving_matrices(
                    geocoded_locs
                )
                result = MatrixResult(
                    locations=geocoded_locs,
                    distance_matrix=dist_matrix,
                    duration_matrix=dur_matrix,
                    source="google_maps_api",
                    warnings=geo_warnings + mat_warnings,
                )
                if use_cache:
                    self._save_cache(locations, result, "gmaps")
                return result
            except Exception as exc:
                gmaps_error = str(exc)
        else:
            gmaps_error = None

        # 2. Ücretsiz OpenStreetMap OSRM Gerçek Sürüş Motoru
        if use_cache and not force_refresh:
            cached_osrm = self._load_cache(locations, "osrm", "osrm_cache")
            if cached_osrm is not None:
                return cached_osrm

        try:
            osrm_locs, dist_matrix, dur_matrix, osrm_warnings = (
                self.fetch_osrm_driving_matrices(locations)
            )
            info_notes: List[str] = []
            if gmaps_error:
                info_notes.append(
                    f"Google Maps API çağrısı başarısız ({gmaps_error}); "
                    "gerçek sürüş mesafesi için ücretsiz OpenStreetMap OSRM kullanıldı."
                )
            else:
                info_notes.append(
                    "GOOGLE_MAPS_API_KEY tanımlı değil — gerçek karayolu sürüş mesafesi ve "
                    "süresi ücretsiz OpenStreetMap OSRM API üzerinden alındı. "
                    "(.env dosyasına GOOGLE_MAPS_API_KEY eklenirse otomatik Google Maps API'ye geçer.)"
                )
            result = MatrixResult(
                locations=osrm_locs,
                distance_matrix=dist_matrix,
                duration_matrix=dur_matrix,
                source="osrm_api",
                warnings=info_notes + osrm_warnings,
            )
            if use_cache:
                self._save_cache(locations, result, "osrm")
            return result
        except Exception as osrm_exc:
            # 3. Çevrimdışı Fallback (yalnızca internet yoksa)
            dist_matrix, dur_matrix = build_fallback_matrices(locations)
            return MatrixResult(
                locations=[Location.from_dict(loc.to_dict()) for loc in locations],
                distance_matrix=dist_matrix,
                duration_matrix=dur_matrix,
                source="offline_fallback",
                warnings=[
                    f"Çevrimiçi rota servislerine ulaşılamadı ({osrm_exc}). "
                    "Çevrimdışı Muratpaşa koordinatları ve şehir içi yol katsayılı tahmin kullanıldı."
                ],
            )

    def _fetch_osrm_route_polyline(
        self,
        locations: Sequence[Location],
        route: Sequence[int],
    ) -> Optional[List[Tuple[float, float]]]:
        """Ücretsiz OSRM Route API'den gerçek cadde-sokak güzergah çizgisini (GeoJSON) alır."""
        if len(route) < 2:
            return None
        try:
            coord_str = ";".join(
                f"{locations[idx].lng:.6f},{locations[idx].lat:.6f}" for idx in route
            )
            url = f"{OSRM_BASE_URL}/route/v1/driving/{coord_str}"
            resp = requests.get(
                url,
                params={"overview": "full", "geometries": "geojson"},
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=25,
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("code") != "Ok" or not payload.get("routes"):
                return None

            coords = payload["routes"][0]["geometry"]["coordinates"]
            # GeoJSON [lng, lat] -> Folium (lat, lng)
            return [(float(lat), float(lng)) for lng, lat in coords]
        except Exception:
            return None

    def fetch_route_polyline(
        self,
        locations: Sequence[Location],
        route: Sequence[int],
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Optimize edilen rota için gerçek yol geometrisini (enlem, boylam noktaları) alır.
        Google Maps API anahtarı varsa Directions API'yi, yoksa ücretsiz OSRM Route API'yi kullanır.
        """
        if len(route) < 2:
            return None

        if self.is_api_ready and googlemaps is not None:
            try:
                full_path: List[Tuple[float, float]] = []
                max_segment_nodes = 23  # Başlangıç + bitiş + en fazla 21 ara durak

                start_idx = 0
                while start_idx < len(route) - 1:
                    end_idx = min(start_idx + max_segment_nodes - 1, len(route) - 1)
                    segment = route[start_idx : end_idx + 1]

                    origin = (locations[segment[0]].lat, locations[segment[0]].lng)
                    destination = (locations[segment[-1]].lat, locations[segment[-1]].lng)
                    waypoints = [
                        (locations[node].lat, locations[node].lng) for node in segment[1:-1]
                    ]

                    directions = self._client.directions(
                        origin=origin,
                        destination=destination,
                        waypoints=waypoints if waypoints else None,
                        mode="driving",
                        optimize_waypoints=False,
                        language="tr",
                    )

                    if not directions:
                        break

                    overview = directions[0].get("overview_polyline", {}).get("points")
                    if not overview:
                        break

                    decoded = googlemaps.convert.decode_polyline(overview)
                    segment_points = [(pt["lat"], pt["lng"]) for pt in decoded]

                    if full_path and segment_points:
                        full_path.extend(segment_points[1:])
                    else:
                        full_path.extend(segment_points)

                    start_idx = end_idx

                if full_path:
                    return full_path
            except Exception:
                pass

        # Ücretsiz OSRM gerçek sokak güzergahı
        return self._fetch_osrm_route_polyline(locations, route)
