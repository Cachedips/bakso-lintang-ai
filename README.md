# Bakso Lintang — AI Engineering Service

Layanan backend berbasis **Python + FastAPI + Gemini API (`google-genai`)** untuk sistem **Bakso Lintang Smart Stock & Business Intelligence** (Tim A26-CS255).

## 1. Permasalahan UMKM & Solusi AI
Pelaku UMKM kedai bakso menghadapi tiga kendala utama dalam pengambilan keputusan harian:
1. **Volatilitas Harga Bahan Baku:** Harga komoditas inti (daging sapi, daging ayam, cabai rawit, bawang merah, bawang putih, tepung tapioka) berfluktuasi cepat sehingga memengaruhi margin keuntungan.
2. **Perubahan Tren Kuliner:** Sulit memantau tren menu atau pola promo F&B yang sedang ramai diminati pelanggan tanpa riset manual.
3. **Keterbatasan Waktu Analisis Owner:** Data proyeksi penjualan harian dan informasi pasar terpisah sehingga membutuhkan ringkasan eksekutif yang singkat dan dapat langsung dieksekusi.

Layanan ini menyelesaikan ketiganya melalui tiga modul AI:
- **Fitur 1 (`app/price_service.py`) — Pemantauan Fluktuasi Harga Bahan Pokok:** Menggunakan *Gemini Google Search Grounding* untuk menarik harga pasar regional terbaru dan memvalidasi kewajaran angkanya dengan *Range Validator* (`Valid` vs `Perlu verifikasi`).
- **Fitur 2 (`app/trend_service.py`) — Radar Tren Makanan Viral:** Menggunakan *Gemini Google Search Grounding* untuk mendeteksi 3–5 tren kuliner F&B yang relevan bagi Bakso Lintang.
- **Fitur 3 (`app/summary_service.py`) — Executive AI Summary Aggregator:** Menggabungkan proyeksi penjualan 7 hari dari tim Data Science, laporan fluktuasi harga, dan radar tren kuliner menjadi narasi ringkasan 1–2 paragraf beserta 3 rekomendasi tindakan bisnis.

## 2. Arsitektur Alur Data & Fallback Strategy
```text
[Nightly Cron Job 22.30 WIB / Manual Refresh]
                     │
                     ▼
        POST /api/v1/ai/run-nightly
           ┌─────────┴─────────┐
           ▼                   ▼
   [Fitur 1: Harga]    [Fitur 2: Tren]   (Gemini 2.5 Flash + Search Grounding)
           │                   │
           └─────────┬─────────┘
                     ▼
     [Fitur 3: Executive Summary Aggregator]  (+ Input Prediksi DS H+1..H+7)
                     │
                     ▼
          [Simpan ke Supabase DB]
   (Jika API Error/Limit -> Fallback Cache 24 Jam: status_data = "Offline Data")
```

<!-- MODEL_EVAL_START -->
## 3. Evaluasi Perbandingan Model V4

Pengujian dilakukan secara adil pada data holdout **14 hari terakhir** dengan 7 fitur eksogen kalender (`Monday`, `Tuesday`, `Wednesday`, `Thursday`, `Saturday`, `Sunday` dengan acuan `Friday`, serta `is_holiday`, tanpa fitur redundan `is_weekend`) + fitur lag (`lag_1`, `lag_7`, `rolling_mean_7`), serta menerapkan aturan segmentasi produk V4 (**Croston SBA** dengan peluruhan *obsolescence decay* untuk 38 menu jarang laku dan penguncian nilai `0` untuk 6 menu tidak aktif >= 180 hari).

| Model / Konfigurasi | MAE | RMSE | MAPE (%) | Ukuran Model | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SARIMAX(1,0,1)(0,0,0)[7]** *(Baseline DS V4)* | 6.0921 | 10.8835 | 40.35% | 0.98 MB | Model statistik musiman mingguan |
| **RandomForestRegressor** *(Machine Learning)* | 6.3947 | 11.0369 | 41.05% | 2.15 MB | Ensemble berbasis pohon keputusan |
| **MLPRegressor** *(Neural Network)* | 6.1306 | 10.9098 | 40.13% | 0.32 MB | Jaringan saraf tiruan non-linier |
| **Hybrid Ensemble (60% SARIMAX + 40% MLPRegressor)** | **6.0972** | **10.8649** | **40.18%** | **1.30 MB** | **Model Terpilih (Produksi V4)** |

> Catatan: MAPE dihitung pada hari dengan permintaan aktual > 0 porsi.

### Alasan Pemilihan Model Terbaik

Model yang dipilih untuk produksi V4 adalah **Hybrid Ensemble (60% SARIMAX + 40% MLPRegressor)** berdasarkan tiga pertimbangan utama berikut:

1. **Performa Akurasi Paling Seimbang dan RMSE Terendah:** Mencapai nilai RMSE terendah sebesar **`10.8649`**, sekaligus menekan MAPE ke **`40.18%`** dibanding **SARIMAX** tunggal (`40.35%`) dan **RandomForestRegressor** (`41.05%`), dengan MAE yang tetap kompetitif (`6.0972`).
2. **Kombinasi Stabilitas Musiman dan Pola Non-Linier:** Memadukan bobot **60% SARIMAX** untuk menangkap pola musiman mingguan dan efek hari libur nasional dengan **40% MLPRegressor** untuk merespons lonjakan permintaan non-linier harian.
3. **Efisiensi Komputasi untuk Produksi Cloud:** Total ukuran artifak model sangat ringan (hanya **1.30 MB**) dengan waktu inferensi di bawah 1 detik sehingga ideal untuk deployment cloud dan eksekusi *nightly pipeline*.
<!-- MODEL_EVAL_END -->

## 4. Sumber API, Dataset, dan Library yang Digunakan

- **Sumber Dataset & Basis Data:**
  - Dataset riwayat transaksi POS UMKM Bakso Lintang (`daily_item_demand.csv` & `sales_final.csv`) dari repositori tim Data Science: https://github.com/Kartika-Nur-Savira/lintang-bakso
  - Dataset resep & matriks konversi Bill of Materials (BOM) operasional dapur UMKM Bakso Lintang (tabel `recipes`).
  - PostgreSQL Database & Cloud Storage dari **Supabase**: https://supabase.com/
- **Sumber API Eksternal:**
  - **Google Gemini API** dengan *Structured Outputs (JSON Schema)*: https://ai.google.dev/
  - **Grounding with Google Search / Gemini Search Grounding** untuk pencarian harga komoditas pangan dan tren kuliner real-time: https://ai.google.dev/gemini-api/docs/google-search
- **Sumber Library & Framework Utama (`requirements.txt`):**
  - **Web & API:** `FastAPI`, `Uvicorn`, `Pydantic`
  - **AI & Cloud SDK:** `google-genai`, `supabase`, `python-dotenv`
  - **Data Science & ML:** `statsmodels`, `scikit-learn`, `pandas`, `numpy`, `joblib`
  - **Testing:** `pytest`, `httpx`
