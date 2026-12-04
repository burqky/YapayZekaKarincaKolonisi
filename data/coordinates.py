"""
Senaryo 4: Antalya - Muratpaşa Kargo Dağıtım Merkezi ve 20 Mağaza Veri Seti.

Tüm adresler Antalya'nın Muratpaşa ilçesindeki gerçek cadde, bulvar, AVM ve
mahallelerden seçilmiştir. Uygulama Google Maps API anahtarı ile çalıştırıldığında
bu adreslerin güncel koordinatları ve standart adresleri Google Maps Geocoding API
üzerinden otomatik olarak doğrulanır.

`lat` ve `lng` alanlarındaki başlangıç değerleri, API anahtarı henüz girilmeden
uygulamayı çevrimdışı (demo) modda inceleyebilmek için gerçek Muratpaşa
koordinatları olarak eklenmiştir.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass
class Location:
    """Kargo dağıtım ağındaki bir durağı (depo veya mağaza) temsil eder."""

    id: int
    name: str
    neighborhood: str
    address: str
    lat: float
    lng: float
    is_depot: bool = False
    formatted_address: str = ""
    coord_source: str = "fallback"

    def to_dict(self) -> Dict[str, Any]:
        """Lokasyonu sözlük yapısına dönüştürür."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Location":
        """Sözlük yapısından Location nesnesi oluşturur."""
        return cls(**data)


# 1 Kargo Dağıtım Merkezi (Depo - Başlangıç/Bitiş) + 20 Muratpaşa Mağazası
DEFAULT_LOCATIONS_RAW: List[Dict[str, Any]] = [
    {
        "id": 0,
        "name": "Muratpaşa Kargo Dağıtım Merkezi (Depo)",
        "neighborhood": "Yüksekalan",
        "address": "Adnan Menderes Bulvarı, Yüksekalan Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8940,
        "lng": 30.7135,
        "is_depot": True,
    },
    {
        "id": 1,
        "name": "MarkAntalya AVM Mağazası",
        "neighborhood": "Tahılpazarı",
        "address": "MarkAntalya AVM, Kazım Özalp Caddesi, Tahılpazarı, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8926,
        "lng": 30.7062,
        "is_depot": False,
    },
    {
        "id": 2,
        "name": "TerraCity AVM Mağazası",
        "neighborhood": "Fener",
        "address": "TerraCity AVM, Tekelioğlu Caddesi, Fener, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8529,
        "lng": 30.7562,
        "is_depot": False,
    },
    {
        "id": 3,
        "name": "Laura AVM Mağazası",
        "neighborhood": "Fener",
        "address": "Laura AVM, Lara Caddesi, Fener, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8548,
        "lng": 30.7483,
        "is_depot": False,
    },
    {
        "id": 4,
        "name": "Shemall AVM Mağazası",
        "neighborhood": "Fener",
        "address": "Shemall AVM, Tekelioğlu Caddesi, Fener, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8565,
        "lng": 30.7478,
        "is_depot": False,
    },
    {
        "id": 5,
        "name": "Işıklar Giyim & Aksesuar Mağazası",
        "neighborhood": "Gençlik",
        "address": "Işıklar Caddesi, Gençlik Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8805,
        "lng": 30.7088,
        "is_depot": False,
    },
    {
        "id": 6,
        "name": "Kaleiçi Hediyelik & Tekstil Mağazası",
        "neighborhood": "Selçuk",
        "address": "Kaleiçi, Selçuk Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8841,
        "lng": 30.7044,
        "is_depot": False,
    },
    {
        "id": 7,
        "name": "Kapalı Yol Elektronik Mağazası",
        "neighborhood": "Kışla",
        "address": "Kazım Özalp Caddesi, Kışla Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8890,
        "lng": 30.7052,
        "is_depot": False,
    },
    {
        "id": 8,
        "name": "Şirinyalı Market & Kozmetik Mağazası",
        "neighborhood": "Şirinyalı",
        "address": "İsmet Gökşen Caddesi, Şirinyalı Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8598,
        "lng": 30.7352,
        "is_depot": False,
    },
    {
        "id": 9,
        "name": "Yeşilbahçe Kitabevi & Kırtasiye",
        "neighborhood": "Yeşilbahçe",
        "address": "Portakal Çiçeği Bulvarı, Yeşilbahçe Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8738,
        "lng": 30.7224,
        "is_depot": False,
    },
    {
        "id": 10,
        "name": "Meydankavağı Yapı Market",
        "neighborhood": "Meydankavağı",
        "address": "Aspendos Bulvarı, Meydankavağı Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8862,
        "lng": 30.7346,
        "is_depot": False,
    },
    {
        "id": 11,
        "name": "Kızıltoprak Mobilya & Dekorasyon",
        "neighborhood": "Kızıltoprak",
        "address": "Aspendos Bulvarı, Kızıltoprak Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8925,
        "lng": 30.7274,
        "is_depot": False,
    },
    {
        "id": 12,
        "name": "Çağlayan Moda & Ayakkabı Mağazası",
        "neighborhood": "Çağlayan",
        "address": "Barınaklar Bulvarı, Çağlayan Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8545,
        "lng": 30.7689,
        "is_depot": False,
    },
    {
        "id": 13,
        "name": "Güzeloba Beyaz Eşya Mağazası",
        "neighborhood": "Güzeloba",
        "address": "Havaalanı Caddesi, Güzeloba Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8569,
        "lng": 30.7885,
        "is_depot": False,
    },
    {
        "id": 14,
        "name": "Lara Örnekköy Spor Mağazası",
        "neighborhood": "Güzeloba",
        "address": "Lara Caddesi, Örnekköy, Güzeloba Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8515,
        "lng": 30.7798,
        "is_depot": False,
    },
    {
        "id": 15,
        "name": "Kırcami Hırdavat & Bahçe Mağazası",
        "neighborhood": "Kırcami",
        "address": "Perge Bulvarı, Kırcami Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8742,
        "lng": 30.7455,
        "is_depot": False,
    },
    {
        "id": 16,
        "name": "Meltem Teknoloji & Bilgisayar Mağazası",
        "neighborhood": "Meltem",
        "address": "Dumlupınar Bulvarı, Meltem Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8866,
        "lng": 30.6788,
        "is_depot": False,
    },
    {
        "id": 17,
        "name": "Bahçelievler Kozmetik & Parfümeri",
        "neighborhood": "Bahçelievler",
        "address": "Konyaaltı Caddesi, Bahçelievler Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8832,
        "lng": 30.6889,
        "is_depot": False,
    },
    {
        "id": 18,
        "name": "Varlık Optik & Saat Mağazası",
        "neighborhood": "Varlık",
        "address": "100. Yıl Bulvarı, Varlık Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8921,
        "lng": 30.6873,
        "is_depot": False,
    },
    {
        "id": 19,
        "name": "Soğuksu Ev Tekstili Mağazası",
        "neighborhood": "Soğuksu",
        "address": "Kazım Karabekir Caddesi, Soğuksu Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8935,
        "lng": 30.6752,
        "is_depot": False,
    },
    {
        "id": 20,
        "name": "Yenigün Züccaciye & Ev Gereçleri",
        "neighborhood": "Yenigün",
        "address": "Mevlana Caddesi, Yenigün Mahallesi, Muratpaşa, Antalya, Türkiye",
        "lat": 36.8988,
        "lng": 30.7212,
        "is_depot": False,
    },
]


def get_default_locations() -> List[Location]:
    """
    Senaryo 4 için varsayılan lokasyon listesini döndürür.

    Index 0: Muratpaşa Kargo Dağıtım Merkezi (Depo / Başlangıç ve Bitiş)
    Index 1..20: Muratpaşa ilçesindeki 20 farklı mağaza
    """
    return [Location(**item) for item in DEFAULT_LOCATIONS_RAW]
