"""Fitur 1: Pemantauan Fluktuasi Harga Bahan Pokok via Gemini Search Grounding."""
from __future__ import annotations

import logging
from typing import Any, Optional

from app.config import (
    COMMODITIES,
    COMMODITY_KEYWORDS,
    KIND_PRICE,
    PRICE_RANGES,
    get_settings,
    today_wib_str,
)
from app.database import get_latest_market_trend_cache, save_market_trend_cache
from app.gemini_client import generate_structured_json
from app.prompts import PRICE_SYSTEM_PROMPT, build_price_user_prompt
from app.schemas import CommodityPrice, PriceLLMOutput, PriceReport

logger = logging.getLogger(__name__)


def normalize_commodity_name(raw_name: str) -> Optional[str]:
    """Memetakan variasi nama bahan dari LLM ke 6 nama komoditas baku."""
    lowered = raw_name.strip().lower()
    for canonical, keywords in COMMODITY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return canonical
    return None


def validate_commodity_item(item: CommodityPrice) -> CommodityPrice:
    """Memeriksa harga_per_kg terhadap batas rentang wajar pasar (PRICE_RANGES)."""
    bounds = PRICE_RANGES.get(item.nama_komoditas)
    if item.harga_per_kg is None:
        item.status_validasi = "Perlu verifikasi"
        item.catatan_validasi = "Harga pasar terbaru tidak ditemukan pada sumber pencarian."
        return item

    if bounds is not None:
        low, high = bounds
        if not (low <= item.harga_per_kg <= high):
            item.status_validasi = "Perlu verifikasi"
            item.catatan_validasi = (
                f"Harga Rp{item.harga_per_kg:,.0f}/kg berada di luar rentang wajar "
                f"(Rp{low:,.0f} - Rp{high:,.0f}/kg)."
            )
            return item

    item.status_validasi = "Valid"
    item.catatan_validasi = None
    return item


def build_validated_price_list(raw_items: list[dict[str, Any]]) -> list[CommodityPrice]:
    """Menyusun tepat 6 komoditas baku secara berurutan dan memvalidasi tiap item."""
    mapped: dict[str, CommodityPrice] = {}

    for raw in raw_items:
        raw_name = str(raw.get("nama_komoditas", "")).strip()
        canonical = normalize_commodity_name(raw_name)
        if not canonical or canonical in mapped:
            continue

        candidate_payload = {**raw, "nama_komoditas": canonical}
        try:
            item = CommodityPrice.model_validate(candidate_payload)
        except Exception as exc:
            logger.warning("Item harga '%s' gagal divalidasi: %s", canonical, exc)
            item = CommodityPrice(
                nama_komoditas=canonical,
                harga_per_kg=None,
                ringkasan="Format data harga dari sumber tidak valid.",
            )
        mapped[canonical] = validate_commodity_item(item)

    ordered_results: list[CommodityPrice] = []
    for canonical in COMMODITIES:
        if canonical in mapped:
            ordered_results.append(mapped[canonical])
        else:
            missing = CommodityPrice(
                nama_komoditas=canonical,
                harga_per_kg=None,
                ringkasan="Komoditas tidak dilaporkan pada hasil pencarian.",
            )
            ordered_results.append(validate_commodity_item(missing))

    return ordered_results


def fetch_commodity_prices(wilayah: Optional[str] = None) -> PriceReport:
    """Menjalankan Fitur 1 dengan fallback otomatis ke cache Supabase 24 jam."""
    target_region = (wilayah or get_settings().region).strip()
    today_str = today_wib_str()

    try:
        raw_json, citations = generate_structured_json(
            system_prompt=PRICE_SYSTEM_PROMPT,
            user_prompt=build_price_user_prompt(target_region, today_str),
            use_search_grounding=True,
            temperature=0.2,
        )
        llm_envelope = PriceLLMOutput.model_validate(raw_json)
        commodities = build_validated_price_list(llm_envelope.komoditas)
        unverified_count = sum(1 for c in commodities if c.status_validasi == "Perlu verifikasi")

        report = PriceReport(
            wilayah=target_region,
            tanggal=today_str,
            ringkasan_pasar=(llm_envelope.ringkasan_pasar or "").strip(),
            komoditas=commodities,
            jumlah_perlu_verifikasi=unverified_count,
            sumber=citations,
            status_data="Live Data",
            is_offline_cache=False,
        )
        save_market_trend_cache(
            kind=KIND_PRICE,
            tanggal=today_str,
            wilayah=target_region,
            payload=report.model_dump(mode="json"),
        )
        return report

    except Exception as exc:
        logger.error("Fitur 1 (Harga Komoditas) gagal, mencoba fallback cache: %s", exc)
        cached = get_latest_market_trend_cache(kind=KIND_PRICE, wilayah=target_region)
        if cached is not None:
            payload, cached_at = cached
            report = PriceReport.model_validate(payload)
            report.status_data = "Offline Data"
            report.is_offline_cache = True
            report.cached_at = cached_at
            return report

        # Fallback terakhir bila database belum memiliki riwayat cache
        fallback_items = [
            validate_commodity_item(
                CommodityPrice(
                    nama_komoditas=name,
                    harga_per_kg=None,
                    ringkasan="Data harga belum tersedia (layanan pencarian offline & cache kosong).",
                )
            )
            for name in COMMODITIES
        ]
        return PriceReport(
            wilayah=target_region,
            tanggal=today_str,
            ringkasan_pasar="Layanan pemantauan harga sedang offline dan belum ada cache 24 jam terakhir.",
            komoditas=fallback_items,
            jumlah_perlu_verifikasi=len(fallback_items),
            sumber=[],
            status_data="Offline Data",
            is_offline_cache=True,
        )