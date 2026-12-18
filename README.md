# Bakso Lintang — AI Engineering Service

Layanan backend berbasis **Python + FastAPI + Gemini API (`google-genai`)** untuk sistem **Bakso Lintang Smart Stock & Business Intelligence** (Tim A26-CS255).

## 1. Permasalahan UMKM & Solusi AI

Pelaku UMKM kedai bakso menghadapi tiga kendala utama dalam pengambilan keputusan harian:

1. **Volatilitas Harga Bahan Baku:** Harga komoditas inti (daging sapi, daging ayam, cabai rawit, bawang merah, bawang putih, tepung tapioka) berfluktuasi cepat sehingga memengaruhi margin keuntungan.
2. **Perubahan Tren Kuliner:** Sulit memantau tren menu atau pola promo F&B yang sedang ramai diminati pelanggan tanpa riset manual.
3. **Keterbatasan Waktu Analisis Owner:** Data proyeksi penjualan harian dan informasi pasar terpisah sehingga membutuhkan ringkasan eksekutif yang singkat dan dapat langsung dieksekusi.

Layanan ini menyelesaikan ketiganya melalui tiga modul AI:

- **Fitur 1 (`app/price_service.py`) — Pemantauan Fluktuasi Harga Bahan Pokok:** Menggunakan _Gemini Google Search Grounding_ untuk menarik harga pasar regional terbaru dan memvalidasi kewajaran angkanya dengan _Range Validator_ (`Valid` vs `Perlu verifikasi`).
- **Fitur 2 (`app/trend_service.py`) — Radar Tren Makanan Viral:** Menggunakan _Gemini Google Search Grounding_ untuk mendeteksi 3–5 tren kuliner F&B yang relevan bagi Bakso Lintang.
- **Fitur 3 (`app/summary_service.py`) — Executive AI Summary Aggregator:** Menggabungkan proyeksi penjualan 7 hari dari tim Data Science, laporan fluktuasi harga, dan radar tren kuliner menjadi narasi ringkasan 1–2 paragraf beserta 3 rekomendasi tindakan bisnis.

## 2. Arsitektur Alur Data & Fallback Strategy

```text
[Nightly Cron Job 22.30 WIB / Manual Refresh]
                     │
                     ▼
        POST /api/v1/ai/run-nightly
           ┌─────────┴─────────┐
           ▼                   ▼
   [Fitur 1: Harga]    [Fitur 2: Tren]   (Gemini 3.5 Flash-Lite + Search Grounding)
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

## 3. Evaluasi Eksperimen & Keputusan Model Produksi

### Tahap 1 — Metodologi & Skema Eksperimen

Pengujian dilakukan secara adil pada data holdout **14 hari terakhir** menggunakan 7 fitur eksogen kalender (`Monday`, `Tuesday`, `Wednesday`, `Thursday`, `Saturday`, `Sunday` dengan acuan `Friday`, serta `is_holiday`, tanpa fitur redundan `is_weekend`) dan fitur lag (`lag_1`, `lag_7`, `rolling_mean_7`). Dari total **69 SKU**, tim memisahkan **25 SKU menu rutin** untuk pemodelan deret waktu di produksi, sedangkan **44 SKU lainnya** (menu _intermittent_/jarang laku dan menu tidak aktif `>= 180` hari) dikelola melalui **kebijakan operasional (non-forecasting)**—catatan bahwa metode **Croston SBA** sempat diuji pada tahap eksplorasi riset sebagai pembanding, tetapi tidak di-deploy ke produksi.

### Tahap 2 — Tabel Perbandingan Model (Eksperimen vs Produksi)

| Model / Konfigurasi                                  |    MAE     |    RMSE     |  MAPE (%)  | Ukuran Model | Keterangan / Status                    |
| :--------------------------------------------------- | :--------: | :---------: | :--------: | :----------: | :------------------------------------- |
| **SARIMAX(1,0,1)(0,0,0)[7]**                         | **6.0921** | **10.8835** | **40.35%** | **0.98 MB**  | **Produksi (Deployed)**                |
| **RandomForestRegressor** _(Machine Learning)_       |   6.3947   |   11.0369   |   41.05%   |   2.15 MB    | Eksperimen Komparasi                   |
| **MLPRegressor** _(Neural Network)_                  |   6.1306   |   10.9098   |   40.13%   |   0.32 MB    | Eksperimen Komparasi                   |
| **Hybrid Ensemble (60% SARIMAX + 40% MLPRegressor)** |   6.0972   |   10.8649   |   40.18%   |   1.30 MB    | Eksperimen Komparasi (Tidak di-deploy) |

> Catatan: MAPE dihitung pada hari dengan permintaan aktual > 0 porsi.

### Tahap 3 — Keputusan Teknis untuk Produksi (Engineering Decision)

Untuk layanan produksi _live API_ (`app/models/sarimax_models.joblib`), tim memutuskan men-deploy **SARIMAX(1,0,1)(0,0,0)[7] tunggal** bagi **25 SKU menu rutin** (sementara **Hybrid Ensemble**, **MLPRegressor**, **RandomForestRegressor**, dan **Croston SBA** tetap sebagai _baseline_ riset/eksperimen komparasi) berdasarkan tiga pertimbangan teknis berikut:

1. **Trade-off Akurasi vs Kompleksitas Sangat Tipis:** Selisih RMSE antara SARIMAX tunggal dan Hybrid Ensemble hanya sekitar **0.02** (`10.8835` vs `10.8649`), sementara **SARIMAX tunggal justru mencatat MAE terendah (`6.0921`)** dibandingkan seluruh model eksperimen lainnya.
2. **Efisiensi & Keringanan Artifak Cloud:** Ukuran artifak model hanya **0.98 MB** (lebih ringan dibandingkan Hybrid Ensemble sebesar `1.30 MB`) dan cukup mengandalkan satu pipeline inferensi (`app/models/sarimax_models.joblib`).
3. **Stabilitas & Kemudahan Pemeliharaan (Maintainability):** Arsitektur tunggal lebih sederhana, deterministik, mudah di-_debug_, serta jauh lebih stabil untuk dieksekusi secara otomatis pada _nightly pipeline_ pukul **22.30 WIB**.
<!-- MODEL_EVAL_END -->

## 4. Sumber API, Dataset, dan Library yang Digunakan

- **Sumber Dataset & Basis Data:**
  - Dataset riwayat transaksi POS UMKM Bakso Lintang (`daily_item_demand.csv` & `sales_final.csv`) dari repositori tim Data Science: https://github.com/Kartika-Nur-Savira/lintang-bakso
  - Dataset resep & matriks konversi Bill of Materials (BOM) operasional dapur UMKM Bakso Lintang (tabel `recipes`).
  - PostgreSQL Database & Cloud Storage dari **Supabase**: https://supabase.com/
- **Sumber API Eksternal:**
  - **Google Gemini API** dengan _Structured Outputs (JSON Schema)_: https://ai.google.dev/
  - **Grounding with Google Search / Gemini Search Grounding** untuk pencarian harga komoditas pangan dan tren kuliner real-time: https://ai.google.dev/gemini-api/docs/google-search
- **Sumber Library & Framework Utama (`requirements.txt`):**
  - **Web & API:** `FastAPI`, `Uvicorn`, `Pydantic`
  - **AI & Cloud SDK:** `google-genai`, `supabase`, `python-dotenv`
  - **Data Science & ML:** `statsmodels`, `scikit-learn`, `pandas`, `numpy`, `joblib`
  - **Testing:** `pytest`, `httpx`

## 5. Tautan Deployment & Daftar Endpoint API

- **Aplikasi Web Utama (Frontend):** https://lintang-bakso.vercel.app
- **API & Swagger Docs (Railway):** https://web-production-4efd8ac6.up.railway.app/docs

| Method | Endpoint | Fungsi Singkat |
| :--- | :--- | :--- |
| `GET` | `/health` | Mengecek status kesehatan layanan, tanggal WIB aktif, dan model Gemini yang digunakan. |
| `POST` | `/api/v1/ai/commodity-prices` | **Fitur 1:** Mengambil fluktuasi harga 6 bahan pokok via Gemini Search Grounding (opsional query `wilayah`). |
| `POST` | `/api/v1/ai/culinary-trends` | **Fitur 2:** Mendeteksi tren kuliner & makanan viral via Gemini Search Grounding (opsional query `wilayah`). |
| `POST` | `/api/v1/ai/executive-summary` | **Fitur 3:** Menggabungkan prediksi DS, harga komoditas, dan tren kuliner menjadi ringkasan eksekutif Owner. |
| `POST` | `/api/v1/ai/predict-sales` | Memprediksi penjualan harian H+1 s/d H+7 menggunakan model SARIMAX dan menyimpannya ke Supabase. |
| `POST` | `/api/v1/ai/calculate-bom` | Menghitung kebutuhan bahan baku bersih (BOM SSoT v3.0) dari prediksi porsi dan sisa stok di Supabase. |
| `POST` | `/api/v1/ai/run-nightly` | Orkestrasi *Nightly Pipeline* lengkap (`predict-sales` → `calculate-bom` → `commodity-prices` → `culinary-trends` → `executive-summary`). |

## 6. Struktur Folder Proyek

```text
bakso-lintang-ai/
├── app/
│   ├── main.py                      # Entrypoint FastAPI, CORS, validasi API Key, dan definisi seluruh endpoint REST
│   ├── config.py                    # Konfigurasi environment (Pydantic Settings), daftar komoditas, dan batas harga wajar
│   ├── schemas.py                   # Skema Pydantic v2 untuk validasi request/response API dan output LLM
│   ├── gemini_client.py             # Wrapper Google Gemini API (Structured JSON, retry, fallback model, Search Grounding)
│   ├── price_service.py             # Layanan Fitur 1: pemantauan harga komoditas & Range Validator
│   ├── trend_service.py             # Layanan Fitur 2: radar tren kuliner viral regional
│   ├── summary_service.py           # Layanan Fitur 3: Executive AI Summary Aggregator & fallback deterministik
│   ├── prompts.py                   # System prompt dan builder user prompt untuk Fitur 1, 2, dan 3
│   ├── forecast_service.py          # Layanan inferensi prediksi penjualan H+1..H+7 (SARIMAX produksi)
│   ├── bom_service.py               # Mesin kalkulasi Bill of Materials (BOM Engine SSoT v3.0)
│   ├── apos_cleaning.py             # Pembersihan & agregasi data transaksi harian mentah APOS
│   ├── json_guardrails.py           # Parsing, normalisasi, dan validasi guardrail JSON output Gemini
│   ├── database.py                  # Integrasi Supabase (persistensi forecast, BOM, dan cache fallback 24 jam)
│   ├── data/                        # Dataset historis permintaan, seed master BOM (CSV), dan parameter model
│   └── models/
│       └── sarimax_models.joblib    # Artifak model SARIMAX produksi terlatih untuk 25 SKU menu rutin
├── scripts/
│   ├── train_models.py              # Skrip pelatihan artifak model SARIMAX & eksperimen pembanding
│   └── evaluate_ai.py               # Skrip evaluasi & komparasi metrik holdout (MAE, RMSE, MAPE)
├── tests/
│   ├── test_ai_services.py          # Unit test Fitur 1–3, fallback cache, dan endpoint /health
│   ├── test_ds_bom_pipeline.py      # Unit test pipeline SARIMAX, BOM Engine, dan /run-nightly
│   └── test_apos_and_guardrails.py  # Unit test pembersihan data APOS dan JSON guardrails
├── .env.example                     # Template variabel environment (tanpa kredensial asli)
├── .gitignore                       # Daftar file/folder yang dikecualikan dari Git (termasuk .env)
├── Procfile                         # Perintah startup server produksi untuk Railway
├── pytest.ini                       # Konfigurasi runner pengujian pytest
├── requirements.txt                 # Daftar dependensi Python proyek
├── vercel.json                      # Konfigurasi deployment opsional untuk Vercel
└── README.md                        # Dokumentasi utama proyek
```

## 7. Panduan Instalasi, Menjalankan Lokal, & Pengujian

1. **Clone repositori dan masuk ke direktori proyek:**
   ```bash
   git clone https://github.com/<username-atau-org>/bakso-lintang-ai.git
   cd bakso-lintang-ai
   ```

2. **Buat virtual environment (opsional, direkomendasikan) dan install dependensi:**
   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1

   pip install -r requirements.txt
   ```

3. **Konfigurasi variabel environment:**
   Salin `.env.example` menjadi `.env`, lalu isi nilainya dengan kredensial masing-masing (jangan pernah meng-commit file `.env` ke repositori):
   ```bash
   cp .env.example .env
   ```
   Daftar variabel pada `.env.example`:
   ```env
   GEMINI_API_KEY=<isi_dengan_api_key_gemini_kamu>
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_TIMEOUT_SECONDS=60.0
   GEMINI_MAX_RETRIES=1

   SUPABASE_URL=<isi_dengan_url_supabase_kamu>
   SUPABASE_KEY=<isi_dengan_service_role_key_supabase_kamu>

   CACHE_TTL_HOURS=24
   REGION=Jawa Timur
   TIMEZONE=Asia/Jakarta
   LOG_LEVEL=INFO
   API_KEY=
   CORS_ORIGINS=*
   ```

4. **Menjalankan server FastAPI secara lokal:**
   Sesuai entrypoint pada `Procfile` (`app.main:app`), jalankan server lokal dengan `uvicorn`:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Setelah server berjalan, dokumentasi interaktif Swagger UI dapat diakses melalui `http://localhost:8000/docs` dan pengecekan status melalui `http://localhost:8000/health`.

5. **Menjalankan seluruh unit test:**
   ```bash
   pytest -v
   ```

