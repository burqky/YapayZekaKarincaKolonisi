"""
Senaryo 4 - Antalya Muratpaşa Kargo Dağıtım Rota Optimizasyonu (Streamlit Arayüzü)

Çalıştırma komutu:
    streamlit run main.py
"""

from __future__ import annotations

import io
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import DEFAULT_ACO_PARAMS, SCENARIO_INFO, get_google_maps_api_key
from core.ant_algorithm import (
    ACOConfig,
    ACOResult,
    AntColonyOptimizer,
    nearest_neighbor_baseline,
)
from core.google_maps_service import GoogleMapsService, MatrixResult
from core.matrix_utils import build_route_summary_df, calculate_tour_metrics
from data.coordinates import Location, get_default_locations
from visual.plotting import (
    create_convergence_figure,
    create_distance_heatmap_figure,
    create_route_map,
    create_static_route_figure,
    save_figure,
)

try:
    from streamlit_folium import st_folium

    HAS_ST_FOLIUM = True
except ImportError:
    HAS_ST_FOLIUM = False


st.set_page_config(
    page_title="Muratpaşa Kargo Rota Optimizasyonu | ACO",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Streamlit oturum durumunu (session_state) başlangıç değerleriyle hazırlar."""
    if "locations" not in st.session_state:
        st.session_state.locations = get_default_locations()
    if "matrix_result" not in st.session_state:
        st.session_state.matrix_result = None
    if "aco_result" not in st.session_state:
        st.session_state.aco_result = None
    if "baseline_cost" not in st.session_state:
        st.session_state.baseline_cost = None
    if "road_polyline" not in st.session_state:
        st.session_state.road_polyline = None
    if "active_objective" not in st.session_state:
        st.session_state.active_objective = "distance"


def load_matrices(
    service: GoogleMapsService,
    locations: List[Location],
    force_refresh: bool = False,
) -> MatrixResult:
    """Google Maps API / önbellek / çevrimdışı mod üzerinden mesafe matrislerini yükler."""
    with st.spinner("Lokasyon koordinatları ve sürüş mesafesi matrisi hazırlanıyor..."):
        result = service.get_locations_and_matrices(
            locations=locations,
            use_cache=True,
            force_refresh=force_refresh,
        )
    st.session_state.matrix_result = result
    return result


def render_folium_map(folium_map) -> None:
    """Folium haritasını streamlit-folium (veya HTML fallback) ile güvenli şekilde çizer."""
    if HAS_ST_FOLIUM:
        st_folium(
            folium_map,
            width=None,
            height=560,
            returned_objects=[],
        )
    else:
        components.html(folium_map._repr_html_(), height=560, scrolling=False)


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    """Matplotlib figürünü indirme butonu için PNG baytlarına dönüştürür."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def main() -> None:
    init_session_state()

    api_key = get_google_maps_api_key()
    gmaps_service = GoogleMapsService(api_key=api_key)

    # İlk açılışta matrisleri hazırla
    if st.session_state.matrix_result is None:
        load_matrices(gmaps_service, st.session_state.locations, force_refresh=False)

    matrix_result: MatrixResult = st.session_state.matrix_result
    active_locations: List[Location] = matrix_result.locations

    # ------------------------------------------------------------------
    # SIDEBAR: Parametre Kontrolleri, API Durumu ve Lokasyon Yönetimi
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Optimizasyon Ayarları")

        # API Durum Göstergesi
        if matrix_result.source == "google_maps_api":
            st.success("Google Maps API aktif (Canlı sürüş mesafesi)")
        elif matrix_result.source == "google_maps_cache":
            st.success("Google Maps API verisi aktif (Yerel önbellek)")
        elif matrix_result.source == "osrm_api":
            st.success("Gerçek Karayolu Sürüş Mesafesi Aktif (OpenStreetMap / OSRM)")
        elif matrix_result.source == "osrm_cache":
            st.success("Gerçek Karayolu Sürüş Mesafesi Aktif (OSRM Yerel Önbellek)")
        else:
            st.warning(
                "Çevrimdışı Demo Modu aktif. Gerçek sürüş mesafesi için internet "
                "bağlantısını kontrol edin veya `.env` dosyasına `GOOGLE_MAPS_API_KEY` ekleyin."
            )

        st.subheader("🎯 Optimizasyon Hedefi")
        objective_label = st.radio(
            "Rota maliyet kriteri:",
            options=["En Kısa Mesafe (km)", "En Kısa Süre (dakika)"],
            index=0,
            help="ACO algoritmasının minimize edeceği maliyet matrisini seçin.",
        )
        objective_key = "distance" if "Mesafe" in objective_label else "duration"

        st.divider()
        st.subheader("🐜 ACO Parametreleri")

        num_ants = st.slider(
            "Karınca Sayısı",
            min_value=5,
            max_value=100,
            value=int(DEFAULT_ACO_PARAMS["num_ants"]),
            step=5,
            help="Her iterasyonda çözüm arayan karınca sayısı.",
        )
        num_iterations = st.slider(
            "İterasyon Sayısı",
            min_value=10,
            max_value=400,
            value=int(DEFAULT_ACO_PARAMS["num_iterations"]),
            step=10,
            help="Algoritmanın toplam tekrar sayısı.",
        )
        alpha = st.slider(
            "Alfa (α) — Feromon Önemi",
            min_value=0.1,
            max_value=5.0,
            value=float(DEFAULT_ACO_PARAMS["alpha"]),
            step=0.1,
            help="Karıncaların mevcut feromon izine ne kadar bağlı kalacağını belirler.",
        )
        beta = st.slider(
            "Beta (β) — Mesafe (Sezgisel) Önemi",
            min_value=0.5,
            max_value=10.0,
            value=float(DEFAULT_ACO_PARAMS["beta"]),
            step=0.5,
            help="Kısa kenarların tercih edilme ağırlığını belirler.",
        )
        evaporation_rate = st.slider(
            "Buharlaşma Oranı (ρ)",
            min_value=0.05,
            max_value=0.95,
            value=float(DEFAULT_ACO_PARAMS["evaporation_rate"]),
            step=0.05,
            help="Her iterasyon sonunda feromonun ne kadarının uçacağını belirler.",
        )

        with st.expander("Gelişmiş Parametreler"):
            q_val = st.number_input(
                "Feromon Sabiti (Q)",
                min_value=1.0,
                max_value=1000.0,
                value=float(DEFAULT_ACO_PARAMS["q"]),
                step=10.0,
            )
            elitist_weight = st.slider(
                "Elitist Pekiştirme Ağırlığı",
                min_value=0.0,
                max_value=5.0,
                value=float(DEFAULT_ACO_PARAMS["elitist_weight"]),
                step=0.5,
                help="0 yapılırsa standart Ant System; >0 ise global en iyi rota pekiştirilir.",
            )
            use_fixed_seed = st.checkbox(
                "Sabit Rastgelelik Tohumu (Seed)",
                value=True,
                help="Aynı parametrelerle tekrarlanabilir sonuçlar üretir.",
            )
            seed_val: Optional[int] = (
                int(
                    st.number_input(
                        "Seed Değeri",
                        min_value=0,
                        max_value=99999,
                        value=int(DEFAULT_ACO_PARAMS["seed"]),
                        step=1,
                    )
                )
                if use_fixed_seed
                else None
            )
            fetch_real_road = st.checkbox(
                "Haritada Gerçek Karayolu Çizgisi (Cadde/Sokak)",
                value=True,
                help="Google Maps Directions API (anahtar varsa) veya ücretsiz OSRM ile gerçek sokak rotası çizer.",
            )

        run_clicked = st.button(
            "🚀 Rotayı Optimize Et (ACO Başlat)",
            type="primary",
            width="stretch",
        )

        st.divider()

        # Ekstra Lokasyon Ekleme (Ödev: "Fazladan lokasyon eklenebilir")
        with st.expander("➕ Yeni Mağaza Ekle (Muratpaşa)"):
            with st.form("add_store_form", clear_on_submit=True):
                new_name = st.text_input("Mağaza Adı", placeholder="Örn: Ermenek Teknoloji Mağazası")
                new_neighborhood = st.text_input("Mahalle", placeholder="Örn: Ermenek")
                new_address = st.text_input(
                    "Açık Adres",
                    placeholder="Örn: Ermenek Mahallesi, Muratpaşa, Antalya, Türkiye",
                )
                col_lat, col_lng = st.columns(2)
                with col_lat:
                    new_lat = st.number_input("Enlem (Fallback)", value=36.8680, format="%.5f")
                with col_lng:
                    new_lng = st.number_input("Boylam (Fallback)", value=30.7600, format="%.5f")
                add_submitted = st.form_submit_button("Mağazayı Listeye Ekle", width="stretch")

            if add_submitted:
                if not new_name.strip() or not new_address.strip():
                    st.error("Lütfen mağaza adı ve açık adresi doldurun.")
                else:
                    next_id = len(st.session_state.locations)
                    lat_val, lng_val, formatted = new_lat, new_lng, ""
                    coord_src = "manual"
                    geo = gmaps_service.geocode_single(new_address.strip())
                    if geo is not None:
                        lat_val, lng_val, formatted = geo
                        coord_src = "google_maps_api" if gmaps_service.is_api_ready else "osm_nominatim"

                    st.session_state.locations.append(
                        Location(
                            id=next_id,
                            name=new_name.strip(),
                            neighborhood=new_neighborhood.strip() or "Muratpaşa",
                            address=new_address.strip(),
                            lat=lat_val,
                            lng=lng_val,
                            is_depot=False,
                            formatted_address=formatted,
                            coord_source=coord_src,
                        )
                    )
                    st.session_state.aco_result = None
                    st.session_state.road_polyline = None
                    load_matrices(gmaps_service, st.session_state.locations, force_refresh=False)
                    st.rerun()

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🔄 Veriyi Yenile", width="stretch", help="Google Maps önbelleğini temizler ve yeniden sorgular."):
                gmaps_service.clear_cache()
                st.session_state.aco_result = None
                st.session_state.road_polyline = None
                load_matrices(gmaps_service, st.session_state.locations, force_refresh=True)
                st.rerun()
        with col_btn2:
            if st.button("↩️ Varsayılan 20 Mağaza", width="stretch"):
                st.session_state.locations = get_default_locations()
                st.session_state.aco_result = None
                st.session_state.road_polyline = None
                load_matrices(gmaps_service, st.session_state.locations, force_refresh=False)
                st.rerun()

    # ------------------------------------------------------------------
    # ANA BAŞLIK VE SENARYO ÖZETİ
    # ------------------------------------------------------------------
    st.title(f"🚚 Senaryo {SCENARIO_INFO['id']}: {SCENARIO_INFO['title']}")
    st.markdown(SCENARIO_INFO["description"])

    if matrix_result.warnings:
        with st.expander(f"ℹ️ Veri Kaynağı ve Uyarılar ({len(matrix_result.warnings)})", expanded=False):
            for warn in matrix_result.warnings:
                st.info(warn)

    # ------------------------------------------------------------------
    # ACO OPTİMİZASYON ÇALIŞTIRMA
    # ------------------------------------------------------------------
    if run_clicked:
        cost_matrix = (
            matrix_result.distance_matrix
            if objective_key == "distance"
            else matrix_result.duration_matrix
        )
        config = ACOConfig(
            num_ants=num_ants,
            num_iterations=num_iterations,
            alpha=alpha,
            beta=beta,
            evaporation_rate=evaporation_rate,
            q=float(q_val),
            elitist_weight=float(elitist_weight),
            start_index=0,
            seed=seed_val,
        )

        progress_bar = st.progress(0, text="Karınca kolonisi rotaları araştırıyor...")

        def on_progress(iteration: int, total: int, best_cost: float) -> None:
            unit = "km" if objective_key == "distance" else "dk"
            pct = int((iteration / total) * 100)
            progress_bar.progress(
                pct,
                text=f"İterasyon {iteration}/{total} — Şu ana kadar en iyi: {best_cost:.2f} {unit}",
            )

        optimizer = AntColonyOptimizer(cost_matrix=cost_matrix, config=config)
        aco_result = optimizer.run(progress_callback=on_progress)
        _, baseline_cost = nearest_neighbor_baseline(cost_matrix=cost_matrix, start_index=0)

        progress_bar.empty()

        road_polyline = None
        if fetch_real_road:
            with st.spinner("Harita için gerçek karayolu güzergah çizgisi alınıyor..."):
                road_polyline = gmaps_service.fetch_route_polyline(
                    active_locations, aco_result.best_route
                )

        st.session_state.aco_result = aco_result
        st.session_state.baseline_cost = baseline_cost
        st.session_state.road_polyline = road_polyline
        st.session_state.active_objective = objective_key

    # ------------------------------------------------------------------
    # KPI METRİK KARTLARI
    # ------------------------------------------------------------------
    aco_result: Optional[ACOResult] = st.session_state.aco_result
    store_count = max(0, len(active_locations) - 1)

    if aco_result is not None:
        total_km, total_min = calculate_tour_metrics(
            aco_result.best_route,
            matrix_result.distance_matrix,
            matrix_result.duration_matrix,
        )
        baseline_val = st.session_state.baseline_cost
        improvement_str = "—"
        if baseline_val and baseline_val > 0:
            imp_pct = ((baseline_val - aco_result.best_cost) / baseline_val) * 100.0
            improvement_str = f"%{imp_pct:+.2f}"

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("En Kısa Toplam Mesafe", f"{total_km:.2f} km")
        k2.metric("Tahmini Toplam Süre", f"{total_min:.1f} dk")
        k3.metric("Ziyaret Edilen Mağaza", f"{store_count} Mağaza (+1 Depo)")
        k4.metric(
            "En Yakın Komşuya Göre İyileşme",
            improvement_str,
            help="ACO sonucunun açgözlü En Yakın Komşu (Nearest Neighbor) rotasına kıyasla kazancı.",
        )
        k5.metric("Hesaplama Süresi", f"{aco_result.elapsed_seconds:.2f} sn")
    else:
        st.info(
            "👈 Sol menüden ACO parametrelerini ayarlayın ve **'🚀 Rotayı Optimize Et (ACO Başlat)'** "
            "butonuna tıklayarak Muratpaşa kargo rotasını hesaplayın."
        )

    # ------------------------------------------------------------------
    # SEKMELER (Harita, Yakınsama Grafiği, Durak Tablosu, Mesafe Matrisi)
    # ------------------------------------------------------------------
    tab_map, tab_chart, tab_table, tab_matrix = st.tabs(
        [
            "🗺️ En Kısa Rota Haritası",
            "📈 İterasyon Yakınsama Grafiği",
            "📋 Rota Sırası ve Mağazalar",
            "🧮 Mesafe / Süre Matrisi",
        ]
    )

    with tab_map:
        st.subheader("Muratpaşa Kargo Dağıtım Haritası")
        if aco_result is not None:
            route_names = " → ".join(
                active_locations[idx].neighborhood
                if idx != 0
                else "DEPO"
                for idx in aco_result.best_route
            )
            st.caption(f"**Optimize Güzergah (Mahalle Sırası):** {route_names}")

        fmap = create_route_map(
            locations=active_locations,
            route=aco_result.best_route if aco_result else None,
            road_polyline=st.session_state.road_polyline,
            distance_matrix=matrix_result.distance_matrix,
            duration_matrix=matrix_result.duration_matrix,
        )
        render_folium_map(fmap)

    with tab_chart:
        st.subheader("İterasyonlara Göre En Kısa Mesafe / Süre Değişimi")
        if aco_result is None:
            st.warning("Yakınsama grafiğini görmek için önce ACO algoritmasını çalıştırın.")
        else:
            is_dist = st.session_state.active_objective == "distance"
            unit_label = "Toplam Mesafe (km)" if is_dist else "Toplam Süre (dakika)"
            fig_conv = create_convergence_figure(
                best_history=aco_result.best_history,
                iteration_best_history=aco_result.iteration_best_history,
                iteration_avg_history=aco_result.iteration_avg_history,
                baseline_cost=st.session_state.baseline_cost,
                unit_label=unit_label,
                title="Senaryo 4 (Muratpaşa) — ACO Yakınsama Grafiği",
            )
            st.pyplot(fig_conv, width="stretch")

            png_bytes = fig_to_png_bytes(fig_conv)
            c_save, c_dl, _ = st.columns([1.3, 1, 1.7])
            with c_save:
                if st.button("💾 Grafikleri `figure/` Klasörüne Kaydet", width="stretch"):
                    conv_path = save_figure(fig_conv, "convergence.png")
                    fig_route_static = create_static_route_figure(
                        locations=active_locations,
                        route=aco_result.best_route,
                        total_distance_km=total_km,
                    )
                    route_path = save_figure(fig_route_static, "rota.png")
                    plt.close(fig_route_static)
                    st.success(f"Kaydedildi: `figure/{conv_path.name}` ve `figure/{route_path.name}`")
            with c_dl:
                st.download_button(
                    label="⬇️ Grafiği PNG İndir",
                    data=png_bytes,
                    file_name="convergence.png",
                    mime="image/png",
                    width="stretch",
                )
            plt.close(fig_conv)

    with tab_table:
        if aco_result is not None:
            st.subheader("Optimize Edilmiş Adım Adım Teslimat Rotası")
            summary_df = build_route_summary_df(
                route=aco_result.best_route,
                locations=active_locations,
                distance_matrix=matrix_result.distance_matrix,
                duration_matrix=matrix_result.duration_matrix,
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)

            csv_data = summary_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Rota Tablosunu CSV Olarak İndir",
                data=csv_data,
                file_name="muratpasa_en_kisa_kargo_rotasi.csv",
                mime="text/csv",
            )
            st.divider()

        st.subheader(f"Kayıtlı Lokasyonlar ({len(active_locations)} Nokta: 1 Depo + {store_count} Mağaza)")
        loc_df = pd.DataFrame(
            [
                {
                    "ID": loc.id,
                    "Tip": "Depo (Başlangıç)" if loc.is_depot else "Mağaza",
                    "Ad": loc.name,
                    "Mahalle": loc.neighborhood,
                    "Adres": loc.formatted_address or loc.address,
                    "Enlem": round(loc.lat, 6),
                    "Boylam": round(loc.lng, 6),
                    "Koordinat Kaynağı": loc.coord_source,
                }
                for loc in active_locations
            ]
        )
        st.dataframe(loc_df, width="stretch", hide_index=True)

    with tab_matrix:
        st.subheader("Sürüş Mesafesi ve Süre Matrisi")
        matrix_view = st.radio(
            "Görüntülenecek matris:",
            options=["Sürüş Mesafesi (km)", "Sürüş Süresi (dk)"],
            horizontal=True,
        )
        if "Mesafe" in matrix_view:
            chosen_matrix = matrix_result.distance_matrix
            unit = "km"
            hm_title = "Muratpaşa Mağazaları Arası Sürüş Mesafesi Matrisi (km)"
        else:
            chosen_matrix = matrix_result.duration_matrix
            unit = "dk"
            hm_title = "Muratpaşa Mağazaları Arası Sürüş Süresi Matrisi (dakika)"

        labels = [loc.name for loc in active_locations]
        fig_hm = create_distance_heatmap_figure(
            matrix=chosen_matrix,
            labels=labels,
            unit_label=unit,
            title=hm_title,
        )
        st.pyplot(fig_hm, width="stretch")
        plt.close(fig_hm)

        with st.expander("Sayısal Matris Tablosu"):
            short_cols = [f"{i}: {loc.neighborhood}" for i, loc in enumerate(active_locations)]
            mat_df = pd.DataFrame(chosen_matrix, index=short_cols, columns=short_cols)
            st.dataframe(mat_df, width="stretch")


if __name__ == "__main__":
    main()
