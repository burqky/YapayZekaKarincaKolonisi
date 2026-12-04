"""
Haversine Mesafe Hesaplama Modülü.

İki WGS84 (enlem, boylam) koordinatı arasındaki büyük çember (kuş uçuşu)
mesafesini kilometre cinsinden hesaplar.

Not: Ödev kapsamında ana mesafe hesabı Google Maps Distance Matrix API
(`mode='driving'`) üzerinden gerçek sürüş mesafesi ile yapılır. Bu modül
yalnızca çevrimdışı demo modunda veya API'den tekil bir hücre dönmediğinde
güvenli yedek (fallback) hesaplaması ve kuş uçuşu / gerçek yol karşılaştırması
için kullanılır.
"""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """
    İki coğrafi koordinat arasındaki kuş uçuşu mesafeyi kilometre (km) olarak döndürür.

    Args:
        lat1: Başlangıç noktası enlemi (derece)
        lng1: Başlangıç noktası boylamı (derece)
        lat2: Hedef noktası enlemi (derece)
        lng2: Hedef noktası boylamı (derece)

    Returns:
        İki nokta arasındaki kuş uçuşu mesafe (km).
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c
