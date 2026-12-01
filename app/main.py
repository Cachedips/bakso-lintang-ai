"""REST API FastAPI untuk layanan AI Engineering Bakso Lintang."""
from __future__ import annotations

import asyncio
import logging
from datetime import date
from typing import Optional

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from app.bom_service import calculate_bom
from app.config import get_settings, today_wib_str
from app.forecast_service import (
    extract_daily_portion_map,
    predict_sales,
    to_sales_forecast_input,
)
from app.price_service import fetch_commodity_prices
from app.schemas import (
    BOMCalculationResponse,
    CalculateBOMRequest,
    ExecutiveSummary,
    PipelineRequest,
    PipelineResponse,
    PredictSalesRequest,
    PredictSalesResponse,
    PriceReport,
    SummaryRequest,
    TrendReport,
)
from app.summary_service import build_executive_summary
from app.trend_service import fetch_culinary_trends

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

app = FastAPI(
    title="Bakso Lintang AI Engineering API",
    description=(
        "REST API layanan AI Engineering untuk pemantauan fluktuasi harga bahan pokok, "
        "radar tren kuliner viral (Gemini Search Grounding), dan Executive AI Summary Aggregator."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Validasi opsional X-API-Key jika API_KEY diatur di environment."""
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key tidak valid atau tidak disertakan.",
        )


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "bakso-lintang-ai",
        "tanggal_wib": today_wib_str(),
        "model": get_settings().gemini_model,
    }


@app.post(
    "/api/v1/ai/commodity-prices",
    response_model=PriceReport,
    tags=["AI Features"],
    dependencies=[Depends(verify_api_key)],
)
def endpoint_commodity_prices(
    wilayah: Optional[str] = Query(default=None, description="Wilayah target, default Jawa Timur"),
) -> PriceReport:
    """Fitur 1: Mengambil fluktuasi harga 6 bahan pokok via Gemini Search Grounding."""
    return fetch_commodity_prices(wilayah=wilayah)


@app.post(
    "/api/v1/ai/culinary-trends",
    response_model=TrendReport,
    tags=["AI Features"],
    dependencies=[Depends(verify_api_key)],
)
def endpoint_culinary_trends(
    wilayah: Optional[str] = Query(default=None, description="Wilayah target, default Jawa Timur"),
) -> TrendReport:
    """Fitur 2: Mendeteksi tren kuliner & makanan viral via Gemini Search Grounding."""
    return fetch_culinary_trends(wilayah=wilayah)


@app.post(
    "/api/v1/ai/executive-summary",
    response_model=ExecutiveSummary,
    tags=["AI Features"],
    dependencies=[Depends(verify_api_key)],
)
def endpoint_executive_summary(payload: SummaryRequest) -> ExecutiveSummary:
    """Fitur 3: Menggabungkan prediksi DS, harga komoditas, dan tren kuliner menjadi ringkasan Owner."""
    return build_executive_summary(
        forecast=payload.forecast,
        harga=payload.harga,
        tren=payload.tren,
        auto_fetch_missing=True,
    )


@app.post(
    "/api/v1/ai/predict-sales",
    response_model=PredictSalesResponse,
    tags=["DS & BOM Pipeline"],
    dependencies=[Depends(verify_api_key)],
)
def endpoint_predict_sales(
    payload: Optional[PredictSalesRequest] = Body(default=None),
) -> PredictSalesResponse:
    """Prediksi penjualan H+1 s/d H+7 menggunakan model SARIMA/SARIMAX dan simpan ke Supabase."""
    req = payload or PredictSalesRequest()
    return predict_sales(
        horizon=req.horizon,
        start_date=req.start_date,
        save_to_db=req.save_to_db,
    )


@app.post(
    "/api/v1/ai/calculate-bom",
    response_model=BOMCalculationResponse,
    tags=["DS & BOM Pipeline"],
    dependencies=[Depends(verify_api_key)],
)
def endpoint_calculate_bom(
    payload: Optional[CalculateBOMRequest] = Body(default=None),
) -> BOMCalculationResponse:
    """Hitung kebutuhan bahan baku (BOM SSoT v3.0) dari prediksi + stok Supabase."""
    req = payload or CalculateBOMRequest()
    return calculate_bom(
        prediksi_porsi=req.prediksi_porsi,
        sisa_stok=req.sisa_stok,
        target_date=req.target_date,
        quantity_col=req.quantity_col,
        demand_factor=req.demand_factor,
        waste_pct=req.waste_pct,
        save_to_db=req.save_to_db,
    )


@app.post(
    "/api/v1/ai/run-nightly",
    response_model=PipelineResponse,
    tags=["Nightly Pipeline"],
    dependencies=[Depends(verify_api_key)],
)
async def endpoint_run_nightly(
    payload: Optional[PipelineRequest] = Body(default=None),
    wilayah: Optional[str] = Query(default=None, description="Wilayah target, default Jawa Timur"),
) -> PipelineResponse:
    """Orkestrasi Nightly Pipeline: Predict Sales -> Calculate BOM -> Commodity Prices -> Culinary Trends -> Executive Summary."""
    req = payload or PipelineRequest()
    errors: list[str] = []

    # 1. Predict Sales (H+1 s/d H+7)
    forecast_resp = await asyncio.to_thread(
        predict_sales,
        horizon=req.horizon,
        save_to_db=req.save_to_db,
    )
    if req.save_to_db and not forecast_resp.saved_to_db:
        errors.append("Hasil prediksi penjualan tidak tersimpan ke Supabase.")

    # 2. Calculate BOM (mengambil porsi H+1 dari hasil Predict Sales)
    target_date_str, portions = extract_daily_portion_map(forecast_resp)
    bom_resp = await asyncio.to_thread(
        calculate_bom,
        prediksi_porsi=portions,
        target_date=date.fromisoformat(target_date_str),
        demand_factor=req.demand_factor,
        waste_pct=req.waste_pct,
        save_to_db=req.save_to_db,
    )
    if req.save_to_db and not bom_resp.saved_to_db:
        errors.append("Daftar belanja BOM tidak tersimpan ke Supabase.")

    # 3. Commodity Prices
    price_report = await asyncio.to_thread(fetch_commodity_prices, wilayah)
    if price_report.is_offline_cache:
        errors.append("Fitur harga komoditas berjalan menggunakan fallback Offline Data.")

    # 4. Culinary Trends
    trend_report = await asyncio.to_thread(fetch_culinary_trends, wilayah)
    if trend_report.is_offline_cache:
        errors.append("Fitur tren kuliner berjalan menggunakan fallback Offline Data.")

    # 5. Executive Summary
    forecast_input = req.forecast or to_sales_forecast_input(forecast_resp)
    summary = await asyncio.to_thread(
        build_executive_summary,
        forecast=forecast_input,
        harga=price_report,
        tren=trend_report,
        auto_fetch_missing=False,
    )
    if summary.is_offline_cache:
        errors.append("Fitur ringkasan eksekutif berjalan menggunakan fallback Offline Data.")

    overall_status = (
        "Offline Data"
        if (price_report.is_offline_cache or trend_report.is_offline_cache or summary.is_offline_cache)
        else "Live Data"
    )

    return PipelineResponse(
        status_data=overall_status,
        forecast=forecast_resp,
        bom=bom_resp,
        harga=price_report,
        tren=trend_report,
        ringkasan=summary,
        errors=errors,
    )
