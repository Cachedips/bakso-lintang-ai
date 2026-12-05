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

<!-- MODEL_EVAL_START -->
## 3. Evaluasi & Perbandingan Model Prediksi (Hybrid Ensemble)

Evaluasi dilakukan secara adil pada holdout **14 hari terakhir** untuk seluruh menu aktif menggunakan fitur kalender V2 (tanpa `is_weekend`): `day_Monday, day_Saturday, day_Sunday, day_Thursday, day_Tuesday, day_Wednesday, is_holiday` + fitur lag (`lag_1`, `lag_7`, `rolling_mean_7`).

| Pendekatan Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| **SARIMAX (Baseline DS)** | 6.0921 | 10.8835 | 40.35% |
| **RandomForestRegressor (ML)** | 6.3947 | 11.0369 | 41.05% |
| **MLPRegressor (Neural Network)** | 6.1306 | 10.9098 | 40.13% |
| **Hybrid Ensemble (60% SARIMAX + 40% MLPRegressor)** | **6.0972** | **10.8649** | **40.18%** |

> Catatan: MAPE dihitung pada hari dengan permintaan aktual > 0 porsi.
<!-- MODEL_EVAL_END -->
