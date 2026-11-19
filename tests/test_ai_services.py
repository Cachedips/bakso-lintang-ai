"""Unit test untuk Fitur 1, Fitur 2, Fitur 3, fallback cache, dan endpoint FastAPI."""
from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.price_service import build_validated_price_list, fetch_commodity_prices
from app.schemas import SalesForecastInput, SourceCitation
from app.summary_service import build_executive_summary
from app.trend_service import fetch_culinary_trends

client = TestClient(app)


def _sample_forecast() -> SalesForecastInput:
    return SalesForecastInput(
        forecast=[
            {"tanggal": date(2026, 11, 20), "prediksi_penjualan_rp": 2500000, "prediksi_porsi": 100},
            {"tanggal": date(2026, 11, 21), "prediksi_penjualan_rp": 3100000, "prediksi_porsi": 124},
        ],
        catatan="Uji unit test",
    )


def test_price_range_validator_flags_outlier():
    raw_items = [
        {"nama_komoditas": "Daging Sapi", "harga_per_kg": 135000, "arah_tren": "naik"},
        {"nama_komoditas": "Cabai Rawit", "harga_per_kg": 950000, "arah_tren": "naik"},  # Outlier
    ]
    results = build_validated_price_list(raw_items)
    assert len(results) == 6

    sapi = next(r for r in results if r.nama_komoditas == "Daging Sapi")
    cabai = next(r for r in results if r.nama_komoditas == "Cabai Rawit Merah")
    tapioka = next(r for r in results if r.nama_komoditas == "Tepung Tapioka")

    assert sapi.status_validasi == "Valid"
    assert cabai.status_validasi == "Perlu verifikasi"
    assert tapioka.status_validasi == "Perlu verifikasi"


@patch("app.price_service.save_market_trend_cache")
@patch("app.price_service.generate_structured_json")
def test_fetch_commodity_prices_live_success(mock_gemini, mock_save):
    mock_gemini.return_value = (
        {
            "ringkasan_pasar": "Harga bahan pokok relatif stabil.",
            "komoditas": [
                {"nama_komoditas": "Daging Sapi", "harga_per_kg": 132000, "arah_tren": "stabil"},
                {"nama_komoditas": "Daging Ayam", "harga_per_kg": 36000, "arah_tren": "turun"},
                {"nama_komoditas": "Cabai Rawit Merah", "harga_per_kg": 45000, "arah_tren": "naik"},
                {"nama_komoditas": "Bawang Merah", "harga_per_kg": 32000, "arah_tren": "stabil"},
                {"nama_komoditas": "Bawang Putih", "harga_per_kg": 38000, "arah_tren": "stabil"},
                {"nama_komoditas": "Tepung Tapioka", "harga_per_kg": 14000, "arah_tren": "stabil"},
            ],
        },
        [SourceCitation(judul="Panel Harga Bapanas", url="https://panelharga.badanpangan.go.id")],
    )

    report = fetch_commodity_prices("Jawa Timur")
    assert report.status_data == "Live Data"
    assert report.is_offline_cache is False
    assert report.jumlah_perlu_verifikasi == 0
    assert len(report.sumber) == 1
    mock_save.assert_called_once()


@patch("app.price_service.get_latest_market_trend_cache")
@patch("app.price_service.generate_structured_json", side_effect=RuntimeError("API Quota Exceeded"))
def test_fetch_commodity_prices_fallback_cache(mock_gemini, mock_cache):
    cached_payload = {
        "wilayah": "Jawa Timur",
        "tanggal": "2026-11-18",
        "ringkasan_pasar": "Cache kemarin",
        "komoditas": [
            {"nama_komoditas": "Daging Sapi", "harga_per_kg": 130000, "status_validasi": "Valid"}
        ],
        "jumlah_perlu_verifikasi": 0,
        "sumber": [],
        "status_data": "Live Data",
        "is_offline_cache": False,
    }
    mock_cache.return_value = (cached_payload, datetime.now(timezone.utc))

    report = fetch_commodity_prices("Jawa Timur")
    assert report.status_data == "Offline Data"
    assert report.is_offline_cache is True
    assert report.cached_at is not None


@patch("app.trend_service.save_market_trend_cache")
@patch("app.trend_service.generate_structured_json")
def test_fetch_culinary_trends_live_success(mock_gemini, mock_save):
    mock_gemini.return_value = (
        {
            "ringkasan_tren": "Bakso kuah pedas dan porsi hemat ramai diminati.",
            "tren": [
                {
                    "nama_tren": "Bakso Kuah Mercon",
                    "kategori": "menu",
                    "tingkat_popularitas": "tinggi",
                    "deskripsi": "Varian bakso dengan kuah cabai rawit pekat banyak dicari.",
                    "relevansi_bakso_lintang": "Dapat dijadikan paket topping sambal ekstra.",
                    "saran_aksi": "Buat paket Bakso Pedas Nampol untuk jam makan siang.",
                    "kata_kunci": ["bakso pedas"],
                    "sumber_berita": ["Media Kuliner"],
                }
            ],
        },
        [],
    )

    report = fetch_culinary_trends("Jawa Timur")
    assert report.status_data == "Live Data"
    assert len(report.tren) == 1
    mock_save.assert_called_once()


@patch("app.summary_service.get_latest_executive_summary_cache", return_value=None)
@patch("app.summary_service.generate_structured_json", side_effect=RuntimeError("Timeout"))
def test_executive_summary_offline_fallback(mock_gemini, mock_cache):
    summary = build_executive_summary(
        forecast=_sample_forecast(),
        harga=None,
        tren=None,
        auto_fetch_missing=False,
    )
    assert summary.status_data == "Offline Data"
    assert summary.is_offline_cache is True
    assert len(summary.rekomendasi) == 3


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"