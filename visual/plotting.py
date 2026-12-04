"""
Görselleştirme Modülü:
- Folium ile interaktif Muratpaşa kargo rota haritası (sıralı durak rozetleri,
  depo vurgusu, gerçek karayolu polyline veya duraklar arası yönlü rota çizgisi)
- Matplotlib ile iterasyonlara göre en kısa mesafe (yakınsama) grafiği
- Matplotlib ile sürüş mesafesi matrisi ısı haritası (heatmap)
- Grafikleri `figure/` klasörüne kaydetme (gitignored)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import folium
from folium.plugins import AntPath
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURE_DIR
from data.coordinates import Location


def create_route_map(
    locations: Sequence[Location],
    route: Optional[Sequence[int]] = None,
    road_polyline: Optional[Sequence[Tuple[float, float]]] = None,
    distance_matrix: Optional[np.ndarray] = None,
    duration_matrix: Optional[np.ndarray] = None,
) -> folium.Map:
    """
    Muratpaşa mağazalarını ve (varsa) ACO ile bulunan en kısa kargo rotasını
    interaktif Folium haritası üzerinde çizer.
    """
    if locations:
        center_lat = float(np.mean([loc.lat for loc in locations]))
        center_lng = float(np.mean([loc.lng for loc in locations]))
    else:
        center_lat, center_lng = 36.8755, 30.7285

    route_map = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Rota çizimi (Directions API polyline varsa gerçek yol, yoksa durak çizgisi)
    if route and len(route) >= 2:
        if road_polyline and len(road_polyline) >= 2:
            line_coords = list(road_polyline)
            route_tooltip = "ACO En Kısa Sürüş Rotası (Google Maps Directions)"
        else:
            line_coords = [(locations[idx].lat, locations[idx].lng) for idx in route]
            route_tooltip = "ACO En Kısa Rota Güzergahı"

        # Hareketli yön gösteren AntPath çizgisi
        AntPath(
            locations=line_coords,
            color="#D94F30",
            pulse_color="#FFF3E0",
            weight=5,
            opacity=0.85,
            delay=900,
            dash_array=[12, 24],
            tooltip=route_tooltip,
        ).add_to(route_map)

    # Durak sırası sözlüğü (mağaza index -> ziyaret sırası)
    visit_order = {}
    leg_info = {}
    if route and len(route) >= 2:
        for step_idx, node_idx in enumerate(route[:-1]):
            visit_order[node_idx] = step_idx
            if step_idx > 0 and distance_matrix is not None and duration_matrix is not None:
                prev_idx = route[step_idx - 1]
                leg_info[node_idx] = (
                    float(distance_matrix[prev_idx, node_idx]),
                    float(duration_matrix[prev_idx, node_idx]),
                )

    # İşaretçileri (Marker) haritaya ekle
    for idx, loc in enumerate(locations):
        order_num = visit_order.get(idx)
        display_addr = loc.formatted_address or loc.address

        extra_html = ""
        if idx in leg_info:
            leg_km, leg_min = leg_info[idx]
            extra_html = (
                f"<br><b>Önceki Duraktan:</b> {leg_km:.2f} km (~{leg_min:.1f} dk)"
            )

        if loc.is_depot or idx == 0:
            popup_html = (
                f"<div style='font-family:sans-serif; min-width:220px;'>"
                f"<h4 style='margin:0 0 6px 0; color:#B91C1C;'>🏢 {loc.name}</h4>"
                f"<b>Rol:</b> Başlangıç & Bitiş Deposu<br>"
                f"<b>Mahalle:</b> {loc.neighborhood}<br>"
                f"<b>Adres:</b> {display_addr}<br>"
                f"<b>Koordinat:</b> {loc.lat:.5f}, {loc.lng:.5f}"
                f"</div>"
            )
            folium.Marker(
                location=[loc.lat, loc.lng],
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=f"DEPO: {loc.name}",
                icon=folium.Icon(color="red", icon="home", prefix="fa"),
            ).add_to(route_map)
        else:
            badge_text = str(order_num) if order_num is not None else str(idx)
            badge_bg = "#1D4ED8" if order_num is not None else "#475569"
            order_label = (
                f"{order_num}. Durak" if order_num is not None else f"Mağaza #{idx}"
            )

            popup_html = (
                f"<div style='font-family:sans-serif; min-width:220px;'>"
                f"<h4 style='margin:0 0 6px 0; color:#1E3A8A;'>📦 {order_label}</h4>"
                f"<b>Mağaza:</b> {loc.name}<br>"
                f"<b>Mahalle:</b> {loc.neighborhood}<br>"
                f"<b>Adres:</b> {display_addr}<br>"
                f"<b>Koordinat:</b> {loc.lat:.5f}, {loc.lng:.5f}"
                f"{extra_html}"
                f"</div>"
            )

            numbered_icon = folium.DivIcon(
                icon_size=(28, 28),
                icon_anchor=(14, 14),
                html=(
                    f"<div style='"
                    f"background:{badge_bg}; color:white; font-weight:700; "
                    f"font-size:12px; width:28px; height:28px; border-radius:50%; "
                    f"display:flex; align-items:center; justify-content:center; "
                    f"border:2px solid #FFFFFF; box-shadow:0 2px 6px rgba(0,0,0,0.35);'>"
                    f"{badge_text}</div>"
                ),
            )
            folium.Marker(
                location=[loc.lat, loc.lng],
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=f"{order_label}: {loc.name}",
                icon=numbered_icon,
            ).add_to(route_map)

    # Harita sınırlarını tüm noktalara göre otomatik ayarla
    if len(locations) >= 2:
        bounds = [[loc.lat, loc.lng] for loc in locations]
        route_map.fit_bounds(bounds, padding=(30, 30))

    folium.LayerControl().add_to(route_map)
    return route_map


def create_static_route_figure(
    locations: Sequence[Location],
    route: Sequence[int],
    total_distance_km: Optional[float] = None,
    title: str = "Senaryo 4 (Muratpaşa) — ACO En Kısa Kargo Dağıtım Rotası",
) -> plt.Figure:
    """
    Optimize edilen rotanın statik koordinat grafiğini Matplotlib ile çizer
    (`figure/rota.png` çıktısı için).
    """
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    # Rota çizgisi ve yön okları
    xs = [locations[idx].lng for idx in route]
    ys = [locations[idx].lat for idx in route]
    ax.plot(xs, ys, color="#D94F30", linewidth=2.2, alpha=0.85, zorder=2, label="ACO En Kısa Rota")

    for step in range(len(route) - 1):
        x1, y1 = locations[route[step]].lng, locations[route[step]].lat
        x2, y2 = locations[route[step + 1]].lng, locations[route[step + 1]].lat
        ax.annotate(
            "",
            xy=(x1 + 0.55 * (x2 - x1), y1 + 0.55 * (y2 - y1)),
            xytext=(x1 + 0.45 * (x2 - x1), y1 + 0.45 * (y2 - y1)),
            arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.4},
            zorder=3,
        )

    # Durak noktaları ve numaraları
    for step_idx, node_idx in enumerate(route[:-1]):
        loc = locations[node_idx]
        if loc.is_depot or node_idx == 0:
            ax.scatter(
                loc.lng,
                loc.lat,
                s=170,
                c="#DC2626",
                marker="s",
                edgecolors="#FFFFFF",
                linewidths=1.8,
                zorder=5,
                label="Depo (Başlangıç/Bitiş)",
            )
            ax.annotate(
                f"DEPO ({loc.neighborhood})",
                (loc.lng, loc.lat),
                xytext=(6, 7),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#991B1B",
            )
        else:
            ax.scatter(
                loc.lng,
                loc.lat,
                s=85,
                c="#1D4ED8",
                edgecolors="#FFFFFF",
                linewidths=1.3,
                zorder=4,
            )
            ax.annotate(
                f"{step_idx}. {loc.neighborhood}",
                (loc.lng, loc.lat),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7.5,
                color="#1E293B",
            )

    subtitle = f" | Toplam Mesafe: {total_distance_km:.2f} km" if total_distance_km is not None else ""
    ax.set_title(f"{title}{subtitle}", fontsize=12, fontweight="bold", pad=12, color="#1E293B")
    ax.set_xlabel("Boylam (Longitude)", fontsize=10, color="#334155")
    ax.set_ylabel("Enlem (Latitude)", fontsize=10, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig.tight_layout()
    return fig


def create_convergence_figure(
    best_history: Sequence[float],
    iteration_best_history: Optional[Sequence[float]] = None,
    iteration_avg_history: Optional[Sequence[float]] = None,
    baseline_cost: Optional[float] = None,
    unit_label: str = "Mesafe (km)",
    title: str = "ACO İterasyonlara Göre En Kısa Rota Yakınsama Grafiği",
) -> plt.Figure:
    """
    İterasyonlara göre global en iyi, iterasyon en iyisi ve iterasyon ortalaması
    değerlerini gösteren Matplotlib grafiği üretir.
    """
    iterations = np.arange(1, len(best_history) + 1)

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBFC")

    if iteration_avg_history is not None and len(iteration_avg_history) == len(iterations):
        ax.plot(
            iterations,
            iteration_avg_history,
            color="#94A3B8",
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            label="İterasyon Ortalaması",
        )

    if iteration_best_history is not None and len(iteration_best_history) == len(iterations):
        ax.plot(
            iterations,
            iteration_best_history,
            color="#3B82F6",
            linewidth=1.4,
            alpha=0.65,
            label="İterasyon En İyisi",
        )

    ax.plot(
        iterations,
        best_history,
        color="#D94F30",
        linewidth=2.6,
        label="Global En İyi (En Kısa Rota)",
    )

    if baseline_cost is not None:
        ax.axhline(
            y=baseline_cost,
            color="#10B981",
            linestyle=":",
            linewidth=1.8,
            label=f"En Yakın Komşu Tabanı ({baseline_cost:.2f})",
        )

    # En iyi noktayı vurgula
    if len(best_history) > 0:
        final_best = float(best_history[-1])
        first_best_iter = int(np.argmin(best_history)) + 1
        ax.scatter(
            [first_best_iter],
            [final_best],
            color="#B91C1C",
            s=55,
            zorder=5,
        )
        ax.annotate(
            f"En İyi: {final_best:.2f} (İter. {first_best_iter})",
            xy=(first_best_iter, final_best),
            xytext=(12, 16),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#FCA5A5"},
            arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.1},
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#1E293B")
    ax.set_xlabel("İterasyon Sayısı", fontsize=10.5, color="#334155")
    ax.set_ylabel(unit_label, fontsize=10.5, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig.tight_layout()
    return fig


def create_distance_heatmap_figure(
    matrix: np.ndarray,
    labels: Sequence[str],
    unit_label: str = "km",
    title: str = "Muratpaşa Mağazaları Arası Sürüş Mesafesi Matrisi",
) -> plt.Figure:
    """N x N mesafe/süre matrisini renkli ısı haritası (heatmap) olarak çizer."""
    short_labels = [
        f"{idx}: {name[:18]}..." if len(name) > 18 else f"{idx}: {name}"
        for idx, name in enumerate(labels)
    ]

    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=115)
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Değer ({unit_label})", fontsize=10)

    ax.set_xticks(np.arange(len(short_labels)))
    ax.set_yticks(np.arange(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=50, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, color="#1E293B")

    # Hücre değerlerini yalnızca matris okunabilir boyuttaysa yazdır
    if matrix.shape[0] <= 25:
        threshold = float(np.max(matrix)) * 0.55 if np.max(matrix) > 0 else 1.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                txt_color = "white" if val > threshold else "#1E293B"
                ax.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=6.8,
                )

    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, filename: str, output_dir: Path = FIGURE_DIR) -> Path:
    """Matplotlib grafiğini `figure/` dizinine PNG olarak kaydeder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    fig.savefig(target, dpi=150, bbox_inches="tight")
    return target
