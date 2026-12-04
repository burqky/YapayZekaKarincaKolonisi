"""
Proje yapılandırma ayarları ve güvenli API anahtarı yönetimi.

API anahtarı öncelikle `.streamlit/secrets.toml` dosyasından, bulunamazsa
`.env` dosyasından (ortam değişkeni) okunur. Gerçek API anahtarı hiçbir zaman
kaynak kodun içine yazılmaz.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Proje dizin sabitleri
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
FIGURE_DIR = BASE_DIR / "figure"

# .env dosyasını yükle (varsa)
load_dotenv(BASE_DIR / ".env")

# Senaryo 4 Proje Bilgileri
SCENARIO_INFO = {
    "id": 4,
    "title": "Antalya Muratpaşa Kargo Dağıtım Rota Optimizasyonu",
    "description": (
        "Antalya'nın Muratpaşa ilçesindeki bir kargo firması, dağıtım merkezinden "
        "çıkarak 20 farklı mağazaya günde 1 kez uğramak ve tekrar merkeze dönmek "
        "zorundadır. Karınca Kolonisi Algoritması (ACO) ve Google Maps API "
        "kullanılarak en kısa sürüş rotası belirlenir."
    ),
    "city": "Antalya",
    "district": "Muratpaşa",
    "center_coords": (36.8755, 30.7285),
}

# Varsayılan Karınca Kolonisi Algoritması (ACO) parametreleri
DEFAULT_ACO_PARAMS = {
    "num_ants": 30,
    "num_iterations": 120,
    "alpha": 1.0,
    "beta": 3.0,
    "evaporation_rate": 0.45,
    "q": 100.0,
    "elitist_weight": 2.0,
    "initial_pheromone": 1.0,
    "seed": 42,
}

# Google Maps API sabitleri
GOOGLE_MAPS_MATRIX_CHUNK_SIZE = 10  # 10x10 = 100 eleman (API tek istek üst sınırı)
ROAD_DISTANCE_FALLBACK_FACTOR = 1.32  # Çevrimdışı modda kuş uçuşu -> şehir içi yol katsayısı
AVG_URBAN_SPEED_KMH = 32.0  # Çevrimdışı modda Muratpaşa ortalama araç hızı (km/sa)

PLACEHOLDER_KEYS = {
    "",
    "BURAYA_GOOGLE_MAPS_API_ANAHTARINIZI_YAZIN",
    "YOUR_GOOGLE_MAPS_API_KEY",
    "YOUR_API_KEY_HERE",
}


def get_google_maps_api_key() -> Optional[str]:
    """
    Google Maps API anahtarını güvenli kaynaklardan sırayla okur:
    1. `.streamlit/secrets.toml` (Streamlit çalışırken)
    2. Ortam değişkenleri / `.env` dosyası (`GOOGLE_MAPS_API_KEY`)

    Returns:
        Geçerli bir API anahtarı bulunursa string, aksi halde None.
    """
    # 1. Streamlit secrets kontrolü (Streamlit dışında çalışırken hata vermez)
    try:
        import streamlit as st

        if "GOOGLE_MAPS_API_KEY" in st.secrets:
            secret_key = str(st.secrets["GOOGLE_MAPS_API_KEY"]).strip()
            if secret_key not in PLACEHOLDER_KEYS:
                return secret_key
    except Exception:
        pass

    # 2. Ortam değişkeni / .env kontrolü
    env_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    if env_key not in PLACEHOLDER_KEYS:
        return env_key

    return None
