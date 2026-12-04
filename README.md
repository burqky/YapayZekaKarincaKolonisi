# 🚚 Antalya Muratpaşa Kargo Dağıtım Rota Optimizasyonu (Senaryo 4)

**Karınca Kolonisi Algoritması (Ant Colony Optimization - ACO)**, **Google Maps API** ve **Streamlit** kullanılarak geliştirilen şehir içi kargo rota optimizasyonu uygulaması.

---

## 📌 Proje ve Senaryo Özeti

- **Seçilen Senaryo (Okul Numarası Son Hanesi: 4):**
  > *"Antalya'nın Muratpaşa ilçesindeki bir kargo firması 20 farklı mağazaya günde 1 kez uğramak zorundadır. En kısa rotayı seçiniz."*
- **Amaç:** Muratpaşa Kargo Dağıtım Merkezinden (Yüksekalan Mah. - Depo) yola çıkan kargo aracının, Muratpaşa ilçesindeki **20 farklı mağazanın** tamamına birer kez uğrayıp tekrar dağıtım merkezine dönmesi için **gerçek karayolu sürüş mesafesine (driving distance)** veya **sürüş süresine** göre en kısa kapalı turu (Asimetrik TSP) bulmak.
- **Kuş Uçuşu Yerine Gerçek Yol Mesafesi:** Proje, `googlemaps` kütüphanesi üzerinden Google Maps **Geocoding API** (gerçek koordinatlar), **Distance Matrix API (`mode="driving"`)** (gerçek sürüş mesafesi ve süresi) ve **Directions API** (harita üzerinde gerçek cadde-sokak güzergahı) kullanır.

---

## 🗺️ Muratpaşa Lokasyon Listesi (1 Depo + 20 Mağaza)

| ID | Tip | Mağaza / Durak Adı | Mahalle |
|---:|---|---|---|
| 0 | Depo (Başlangıç/Bitiş) | Muratpaşa Kargo Dağıtım Merkezi | Yüksekalan |
| 1 | Mağaza | MarkAntalya AVM Mağazası | Tahılpazarı |
| 2 | Mağaza | TerraCity AVM Mağazası | Fener |
| 3 | Mağaza | Laura AVM Mağazası | Fener |
| 4 | Mağaza | Shemall AVM Mağazası | Fener |
| 5 | Mağaza | Işıklar Giyim & Aksesuar Mağazası | Gençlik |
| 6 | Mağaza | Kaleiçi Hediyelik & Tekstil Mağazası | Selçuk |
| 7 | Mağaza | Kapalı Yol Elektronik Mağazası | Kışla |
| 8 | Mağaza | Şirinyalı Market & Kozmetik Mağazası | Şirinyalı |
| 9 | Mağaza | Yeşilbahçe Kitabevi & Kırtasiye | Yeşilbahçe |
| 10 | Mağaza | Meydankavağı Yapı Market | Meydankavağı |
| 11 | Mağaza | Kızıltoprak Mobilya & Dekorasyon | Kızıltoprak |
| 12 | Mağaza | Çağlayan Moda & Ayakkabı Mağazası | Çağlayan |
| 13 | Mağaza | Güzeloba Beyaz Eşya Mağazası | Güzeloba |
| 14 | Mağaza | Lara Örnekköy Spor Mağazası | Güzeloba |
| 15 | Mağaza | Kırcami Hırdavat & Bahçe Mağazası | Kırcami |
| 16 | Mağaza | Meltem Teknoloji & Bilgisayar Mağazası | Meltem |
| 17 | Mağaza | Bahçelievler Kozmetik & Parfümeri | Bahçelievler |
| 18 | Mağaza | Varlık Optik & Saat Mağazası | Varlık |
| 19 | Mağaza | Soğuksu Ev Tekstili Mağazası | Soğuksu |
| 20 | Mağaza | Yenigün Züccaciye & Ev Gereçleri | Yenigün |

> 💡 Streamlit arayüzündeki **"➕ Yeni Mağaza Ekle"** bölümü ile Muratpaşa'dan fazladan mağazalar da kolayca eklenebilir.

---

## 📁 Proje Klasör Yapısı

```text
aco_yol_optimizasyonu/
├── main.py                             # Streamlit ana uygulama dosyası
├── aco_muratpasa_senaryo4.ipynb        # Adım adım açıklamalı Jupyter Notebook teslim dosyası
├── config.py                           # Sabitler, varsayılan ACO parametreleri ve güvenli API anahtarı okuyucu
├── requirements.txt                    # Gerekli Python kütüphaneleri
├── README.md                           # Proje dokümantasyonu (zorunlu)
├── .gitignore                          # .env, .streamlit/secrets.toml, figure/, cache/ koruması
├── .env.example                        # API anahtarı için örnek ortam dosyası (anahtar içermez)
├── .streamlit/
│   ├── config.toml                     # Streamlit arayüz tema ayarları
│   └── secrets.toml.example            # Streamlit secrets şablonu (anahtar içermez)
├── data/
│   ├── __init__.py
│   └── coordinates.py                  # Senaryo 4: Muratpaşa depo + 20 mağaza veri seti
├── core/
│   ├── __init__.py
│   ├── haversine.py                    # Kuş uçuşu (Haversine) mesafe hesabı (fallback/karşılaştırma)
│   ├── matrix_utils.py                 # Rota özet tablosu, tur metrikleri ve matris yardımcıları
│   ├── google_maps_service.py          # Geocoding, 10x10 parçalı Distance Matrix, Directions ve önbellekleme
│   └── ant_algorithm.py                # Sıfırdan yazılmış Karınca Kolonisi Algoritması (ACO) + En Yakın Komşu
├── visual/
│   ├── __init__.py
│   └── plotting.py                     # Folium rota haritası, rota.png, convergence.png ve matris ısı haritası
├── figure/                             # Çalışma anında üretilen grafikler (.gitignore ile korunur)
│   ├── rota.png
│   └── convergence.png
└── tests/
    ├── __init__.py
    └── test_aco.py                     # Birim testler
```

---

## ⚙️ Kurulum Adımları

### 1. Depoyu Klonlayın ve Sanal Ortam Oluşturun

```bash
git clone https://github.com/burqky/YapayZekaKarincaKolonisi.git
cd YapayZekaKarincaKolonisi

python -m venv .venv
```

Sanal ortamı etkinleştirin:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Bağımlılıkları Yükleyin

```bash
pip install -r requirements.txt
```

### 3. Google Maps API Anahtarını Yapılandırın (Gizlilik ve Güvenlik)

1. [Google Cloud Console](https://console.cloud.google.com/) üzerinden bir proje oluşturun ve şu API'leri etkinleştirin:
   - **Geocoding API** (adreslerden gerçek koordinat almak için)
   - **Distance Matrix API** (gerçek sürüş mesafe/süre matrisi için)
   - **Directions API** (isteğe bağlı: haritada cadde bazlı sürüş çizgisi için)
2. Oluşturduğunuz API anahtarını aşağıdaki **iki yöntemden biriyle** yerel olarak kaydedin:

- **Yöntem A — `.env` dosyası (Hem Notebook hem Streamlit için önerilen):**
  ```bash
  cp .env.example .env
  ```
  `.env` dosyasını açıp kendi anahtarınızı yazın:
  ```env
  GOOGLE_MAPS_API_KEY="AIzaSy...KENDI_ANAHTARINIZ..."
  ```

- **Yöntem B — `.streamlit/secrets.toml` dosyası (Streamlit için):**
  ```bash
  cp .streamlit/secrets.toml.example .streamlit/secrets.toml
  ```
  `.streamlit/secrets.toml` içine yazın:
  ```toml
  GOOGLE_MAPS_API_KEY = "AIzaSy...KENDI_ANAHTARINIZ..."
  ```

> 🔒 **Güvenlik Notu:** `.env`, `.streamlit/secrets.toml`, `figure/` ve `data/cache/` klasörleri `.gitignore` dosyasında tanımlıdır. Gerçek API anahtarınız hiçbir zaman GitHub deposuna yüklenmez.
>
> 💡 **Kartsız / Ücretsiz Gerçek Sürüş Desteği (OpenStreetMap OSRM):** Google Maps API anahtarı henüz girilmemişse uygulama kuş uçuşu mesafe kullanmak yerine otomatik olarak ücretsiz **OpenStreetMap OSRM (`driving`)** motoruna bağlanır ve Antalya Muratpaşa'nın gerçek karayolu sürüş mesafesini, süresini ve cadde-sokak güzergah çizgisini çeker. `.env` dosyasına `GOOGLE_MAPS_API_KEY` eklendiğinde otomatik olarak Google Maps API kullanılır. Yalnızca internet bağlantısı yoksa çevrimdışı Haversine yedeği devreye girer.

---

## 🚀 Çalıştırma

### Streamlit Web Uygulaması

```bash
streamlit run main.py
```

Arayüzde yapabilecekleriniz:
- Sol menüden **Karınca Sayısı**, **İterasyon Sayısı**, **Alfa ($\alpha$)**, **Beta ($\beta$)**, **Buharlaşma Oranı ($\rho$)**, **Feromon Sabiti ($Q$)** ve **Elitist Ağırlık** parametrelerini dinamik olarak ayarlama
- Optimizasyon hedefini **En Kısa Mesafe (km)** veya **En Kısa Süre (dakika)** olarak seçme
- **En Kısa Rota Haritası** sekmesinde Folium üzerinde sıralı durak rozetleri ve hareketli güzergah çizgisini inceleme
- **İterasyon Yakınsama Grafiği** sekmesinde her iterasyondaki mesafe düşüşünü takip etme ve PNG olarak indirme / `figure/` klasörüne kaydetme
- **Rota Sırası ve Mağazalar** sekmesinde adım adım teslimat tablosunu CSV olarak dışa aktarma
- **Mesafe / Süre Matrisi** sekmesinde 21×21 asimetrik sürüş matrisini ısı haritası olarak görüntüleme
- İsteğe bağlı olarak Muratpaşa'dan yeni mağazalar ekleme

### Jupyter Notebook

```bash
jupyter notebook aco_muratpasa_senaryo4.ipynb
```

> ⚠️ **Teslim Öncesi Hatırlatma:** `aco_muratpasa_senaryo4.ipynb` dosyasının en üstündeki Markdown hücresinde yer alan **Adınız**, **Soyadınız**, **Okul Numaranız** ve **GitHub Repo Bağlantısı** alanlarını kendi bilgilerinizle güncelleyip tüm hücreleri çalıştırarak kaydedin.

### Birim Testleri Çalıştırma

```bash
python -m unittest discover -s tests -v
```

---

## 🧠 Karınca Kolonisi Algoritması (ACO) Matematiksel Özeti

1. **Geçiş Olasılığı:** $i$ noktasındaki bir karıncanın henüz ziyaret edilmemiş $j \in U$ mağazasını seçme olasılığı:
   $$P_{ij} = \frac{\tau_{ij}^{\alpha} \cdot \eta_{ij}^{\beta}}{\sum_{k \in U} \tau_{ik}^{\alpha} \cdot \eta_{ik}^{\beta}}$$
   - $\tau_{ij}$: $(i, j)$ kenarındaki feromon miktarı
   - $\eta_{ij} = 1 / d_{ij}$: Sezgisel görünürlük (kısa mesafelere yüksek öncelik)
   - $\alpha$: Feromon izine bağlılık katsayısı
   - $\beta$: Mesafe bilgisine verilen önem katsayısı

2. **Feromon Buharlaşması ve Güncellenmesi:** Her iterasyon sonunda tüm kenarlardaki feromon buharlaşır, ardından her karınca tur uzunluğu $L_m$ ile ters orantılı feromon bırakır ve global en iyi rota elitist ağırlık ($e$) ile pekiştirilir:
   $$\tau_{ij} \leftarrow (1 - \rho)\,\tau_{ij} + \sum_{m=1}^{M} \frac{Q}{L_m} + e \cdot \frac{Q}{L_{\text{best}}}$$

3. **Asimetrik Sürüş Desteği:** Muratpaşa'daki tek yönlü caddeler ve bulvar dönüşleri nedeniyle $d(i, j) \neq d(j, i)$ olabileceğinden algoritma yönlü (asimetrik) maliyet matrisleriyle tam uyumludur.

4. **Google Maps API Kota ve Limit Yönetimi:** Distance Matrix API tek istekte en fazla 100 eleman kabul ettiği için `21 x 21 = 441` elemanlık matris otomatik olarak `10 x 10` bloklara bölünerek sorgulanır ve yerel önbelleğe (`data/cache/`) alınır.
