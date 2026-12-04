from datetime import date

from app.apos_cleaning import (
    clean_apos_daily_rows,
    to_portion_map_for_bom,
    to_sales_forecast_input,
)
from app.json_guardrails import (
    parse_and_validate_price_json,
    parse_and_validate_summary_json,
    parse_and_validate_trend_json,
    to_supabase_payload,
)


def test_clean_apos_daily_rows_and_aggregations():
    raw_rows = [
        {"tanggal": "2026-12-01", "item_name": "Bakso Urat", "porsi": "50", "penjualan_rp": "Rp 1.250.000"},
        {"tanggal": "01/12/2026", "item_name": "Bakso Urat", "porsi": "50", "penjualan_rp": "1250000"},  # duplikat
        {"tanggal": "2026-12-01", "item_name": "Bakso Halus", "porsi": "40", "penjualan_rp": "Rp 800.000"},
        {"tanggal": "", "item_name": "Bakso Urat", "porsi": "10", "penjualan_rp": "250000"},  # tanggal kosong
        {"tanggal": "2026-12-01", "item_name": "Es Teh", "porsi": "-5", "penjualan_rp": "15000"},  # negatif
    ]
    df_clean, rejected = clean_apos_daily_rows(raw_rows)

    assert len(df_clean) == 2
    assert len(rejected) == 3

    bom_map = to_portion_map_for_bom(df_clean, target_date=date(2026, 12, 1))
    assert bom_map == {"Bakso Urat": 50.0, "Bakso Halus": 40.0}

    fc_input = to_sales_forecast_input(df_clean)
    assert len(fc_input.forecast) == 1
    assert fc_input.forecast[0].prediksi_porsi == 90
    assert fc_input.forecast[0].prediksi_penjualan_rp == 2050000.0


def test_json_guardrails_parsing_and_supabase_payload():
    raw_price = """```json
    {
      "ringkasan_pasar": "Harga cenderung stabil.",
      "komoditas": [
        {"nama_komoditas": "Daging Sapi", "harga_per_kg": "Rp 135.000", "arah_tren": "stabil"}
      ]
    }
    ```"""
    price_report = parse_and_validate_price_json(raw_price)
    assert len(price_report.komoditas) == 6
    assert price_report.komoditas[0].harga_per_kg == 135000.0
    assert price_report.komoditas[0].status_validasi == "Valid"

    raw_trend = {
        "ringkasan_tren": "Menu kuah pedas populer.",
        "tren": [
            {
                "nama_tren": "Bakso Mercon",
                "kategori": "menu",
                "tingkat_popularitas": "tinggi",
                "deskripsi": "Varian bakso pedas banyak diminati.",
                "relevansi_bakso_lintang": "Relevan untuk menu andalan kedai.",
                "saran_aksi": "Tambahkan level kepedasan di menu."
            }
        ],
    }
    trend_report = parse_and_validate_trend_json(raw_trend)
    assert len(trend_report.tren) == 1

    raw_summary = {
        "ringkasan_eksekutif": "Penjualan diproyeksikan stabil sepanjang minggu depan.\n\nHarga bahan utama terkendali dan siap mendukung operasional.",
        "rekomendasi": [
            {
                "judul": "Optimalkan Stok Harian",
                "aksi": "Sesuaikan belanja bahan utama dengan proyeksi porsi harian.",
                "alasan": "Mencegah kelebihan stok saat hari biasa.",
                "prioritas": "tinggi",
            }
        ],
    }
    summary = parse_and_validate_summary_json(raw_summary)
    assert len(summary.rekomendasi) == 3
    payload = to_supabase_payload(summary)
    assert "ringkasan_eksekutif" in payload and "rekomendasi" in payload
