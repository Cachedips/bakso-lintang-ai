"""REST API FastAPI untuk layanan AI Engineering Bakso Lintang."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings, today_wib_str
from app.price_service import fetch_commodity_prices
from app.schemas import (
    ExecutiveSummary,
    PipelineRequest,
    PipelineResponse,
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
    "/api/v1/ai/run-nightly",
    response_model=PipelineResponse,
    tags=["Nightly Pipeline"],
    dependencies=[Depends(verify_api_key)],
)
async def endpoint_run_nightly(
    payload: PipelineRequest,
    wilayah: Optional[str] = Query(default=None, description="Wilayah target, default Jawa Timur"),
) -> PipelineResponse:
    """Orkestrasi Nightly Pipeline (22.30 WIB): jalankan Fitur 1 & 2 paralel lalu Fitur 3."""
    errors: list[str] = []

    price_task = asyncio.to_thread(fetch_commodity_prices, wilayah)
    trend_task = asyncio.to_thread(fetch_culinary_trends, wilayah)
    price_report, trend_report = await asyncio.gather(price_task, trend_task)

    if price_report.is_offline_cache:
        errors.append("Fitur harga komoditas berjalan menggunakan fallback Offline Data.")
    if trend_report.is_offline_cache:
        errors.append("Fitur tren kuliner berjalan menggunakan fallback Offline Data.")

    summary = await asyncio.to_thread(
        build_executive_summary,
        forecast=payload.forecast,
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
        harga=price_report,
        tren=trend_report,
        ringkasan=summary,
        errors=errors,
    )
