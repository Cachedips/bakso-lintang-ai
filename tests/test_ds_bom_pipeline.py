"""Unit test untuk integrasi Predict Sales (Safira), BOM Engine (Aftita), dan Run Nightly."""
from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.bom_service import BOMEngine, calculate_bom
from app.forecast_service import predict_sales
from app.main import app
from app.schemas import (
    CommodityPrice,
    ExecutiveSummary,
    FoodTrend,
    PriceReport,
    Recommendation,
    TrendReport,
)

client = TestClient(app)


def _baseline_portions() -> dict[str, float]:
    return {
        "FG001": 100,
        "FG002": 50,
        "FG003": 50,
        "FG004": 40,
        "FG005": 50,
    }


def _baseline_stocks() -> dict[str, float]:
    return {
        "ING001": 800,
        "ING002": 500,
        "ING003": 0,
        "ING004": 100,
        "ING005": 100,
        "ING006": 1200,
        "ING007": 500,
        "ING008": 250,
        "ING009": 50,
        "ING010": 50,
        "ING011": 200,
        "ING012": 5000,
        "ING013": 500,
        "ING014": 5,
        "ING015": 0,
        "ING016": 800,
        "ING017": 1500,
        "ING018": 0,
        "ING019": 1000,
        "ING020": 100,
        "ING021": 200,
        "ING022": 300,
    }


@patch("app.forecast_service.save_forecast_run_and_items", return_value=("run-123", True))
def test_predict_sales_service_and_db_save(mock_save):
    resp = predict_sales(horizon=7, start_date=date(2026, 12, 2), save_to_db=True)

    assert resp.run_id == "run-123"
    assert resp.saved_to_db is True
    assert resp.horizon == 7
    assert len(resp.daily_totals) == 7
    assert len(resp.menu_forecasts) == 35  # 5 menu aktif x 7 hari
    assert all(m.forecast >= 0 for m in resp.menu_forecasts)
    assert all(m.forecast_safe_stock >= m.forecast for m in resp.menu_forecasts)
    mock_save.assert_called_once()


@patch("app.forecast_service.save_forecast_run_and_items", return_value=("run-api-1", True))
def test_predict_sales_endpoint(mock_save):
    res = client.post("/api/v1/ai/predict-sales", json={"horizon": 7, "save_to_db": True})
    assert res.status_code == 200
    body = res.json()
    assert body["run_id"] == "run-api-1"
    assert body["saved_to_db"] is True
    assert len(body["daily_totals"]) == 7
    assert len(body["menu_forecasts"]) == 35


def test_bom_engine_tc01_and_opsi_a():
    engine = BOMEngine.from_csv_dir()

    res_b = engine.calculate(_baseline_portions(), _baseline_stocks(), demand_factor=1.0)
    assert res_b["parameters"]["stock_mode"] == "opsi_b"
    assert res_b["parameters"]["total_adonan_gram"] == pytest.approx(10000.0, abs=0.001)
    assert res_b["summary"]["total_ingredients"] == 22
    assert res_b["summary"]["items_to_buy"] == 20
    assert res_b["summary"]["total_estimasi_biaya"] == pytest.approx(655000.0, abs=0.01)

    res_a = engine.calculate(_baseline_portions(), sisa_stok=None, demand_factor=1.0)
    assert res_a["parameters"]["stock_mode"] == "opsi_a_fallback"
    assert res_a["summary"]["items_to_buy"] == 22
    assert res_a["summary"]["total_estimasi_biaya"] == pytest.approx(700000.0, abs=0.01)


@patch("app.bom_service.save_purchase_list_and_items", return_value=("pl-123", True))
@patch("app.bom_service.get_latest_ingredient_stocks")
def test_calculate_bom_reads_supabase_stock_and_saves(mock_stocks, mock_save):
    mock_stocks.return_value = _baseline_stocks()

    res = calculate_bom(
        prediksi_porsi=_baseline_portions(),
        target_date=date(2026, 12, 2),
        save_to_db=True,
    )
    assert res.purchase_list_id == "pl-123"
    assert res.saved_to_db is True
    assert res.parameters["stock_mode"] == "opsi_b"
    assert res.summary["total_estimasi_biaya"] == pytest.approx(655000.0, abs=0.01)
    mock_stocks.assert_called_once()
    mock_save.assert_called_once()


@patch("app.bom_service.save_purchase_list_and_items", return_value=("pl-api-1", True))
@patch("app.bom_service.get_latest_ingredient_stocks", return_value=None)
def test_calculate_bom_endpoint_auto_forecast_and_opsi_a(mock_stocks, mock_save):
    res = client.post("/api/v1/ai/calculate-bom", json={"save_to_db": True})
    assert res.status_code == 200
    body = res.json()
    assert body["purchase_list_id"] == "pl-api-1"
    assert body["saved_to_db"] is True
    assert body["parameters"]["stock_mode"] == "opsi_a_fallback"
    assert body["summary"]["total_ingredients"] == 22
    mock_stocks.assert_called_once()
    mock_save.assert_called_once()


@patch("app.main.build_executive_summary")
@patch("app.main.fetch_culinary_trends")
@patch("app.main.fetch_commodity_prices")
@patch("app.bom_service.save_purchase_list_and_items", return_value=("pl-nightly", True))
@patch("app.bom_service.get_latest_ingredient_stocks", return_value=None)
@patch("app.forecast_service.save_forecast_run_and_items", return_value=("run-nightly", True))
def test_run_nightly_full_pipeline(
    mock_fc_save,
    mock_stocks,
    mock_bom_save,
    mock_prices,
    mock_trends,
    mock_summary,
):
    mock_prices.return_value = PriceReport(
        wilayah="Jawa Timur",
        tanggal="2026-12-01",
        ringkasan_pasar="Harga stabil.",
        komoditas=[
            CommodityPrice(nama_komoditas="Daging Sapi", harga_per_kg=132000, status_validasi="Valid")
        ],
        status_data="Live Data",
        is_offline_cache=False,
    )
    mock_trends.return_value = TrendReport(
        wilayah="Jawa Timur",
        tanggal="2026-12-01",
        ringkasan_tren="Bakso pedas viral.",
        tren=[
            FoodTrend(
                nama_tren="Bakso Kuah Mercon",
                kategori="menu",
                tingkat_popularitas="tinggi",
                deskripsi="Bakso pedas dengan kuah cabai rawit pekat diminati.",
                relevansi_bakso_lintang="Cocok untuk menu Bakso Mercon Besar.",
                saran_aksi="Promosikan paket pedas saat jam makan siang.",
            )
        ],
        status_data="Live Data",
        is_offline_cache=False,
    )
    mock_summary.return_value = ExecutiveSummary(
        ringkasan_eksekutif=(
            "Proyeksi penjualan 7 hari ke depan menunjukkan permintaan stabil pada menu utama.\n\n"
            "Kebutuhan bahan baku sudah dihitung dan harga komoditas dalam batas wajar."
        ),
        rekomendasi=[
            Recommendation(
                judul="Siapkan Stok H+1",
                aksi="Belanja bahan baku sesuai daftar belanja netto besok pagi.",
                alasan="Menjaga ketersediaan adonan bakso tanpa overstock.",
                prioritas="tinggi",
            ),
            Recommendation(
                judul="Promo Menu Pedas",
                aksi="Sorot Bakso Mercon Besar di kasir dan media sosial.",
                alasan="Selaras dengan tren kuliner pedas yang sedang populer.",
                prioritas="sedang",
            ),
            Recommendation(
                judul="Pantau Harga Daging",
                aksi="Cek harga daging sapi mingguan bersama pemasok tetap.",
                alasan="Menjaga margin keuntungan tetap stabil.",
                prioritas="rendah",
            ),
        ],
        status_data="Live Data",
        is_offline_cache=False,
    )

    res = client.post("/api/v1/ai/run-nightly")
    assert res.status_code == 200
    body = res.json()
    assert body["status_data"] == "Live Data"
    assert body["forecast"]["run_id"] == "run-nightly"
    assert body["bom"]["purchase_list_id"] == "pl-nightly"
    assert body["harga"]["status_data"] == "Live Data"
    assert body["tren"]["status_data"] == "Live Data"
    assert len(body["ringkasan"]["rekomendasi"]) == 3
    assert body["errors"] == []
