"""Fitur 2: Radar Tren Makanan & Kuliner Viral via Gemini Search Grounding."""
from __future__ import annotations

import logging
from typing import Optional

from app.config import KIND_TREND, get_settings, today_wib_str
from app.database import get_latest_market_trend_cache, save_market_trend_cache
from app.gemini_client import generate_structured_json
from app.prompts import TREND_SYSTEM_PROMPT, build_trend_user_prompt
from app.schemas import FoodTrend, TrendLLMOutput, TrendReport

logger = logging.getLogger(__name__)


def fetch_culinary_trends(wilayah: Optional[str] = None) -> TrendReport:
    """Menjalankan Fitur 2 dengan fallback otomatis ke cache Supabase 24 jam."""
    target_region = (wilayah or get_settings().region).strip()
    today_str = today_wib_str()

    try:
        raw_json, citations = generate_structured_json(
            system_prompt=TREND_SYSTEM_PROMPT,
            user_prompt=build_trend_user_prompt(target_region, today_str),
            use_search_grounding=True,
            temperature=0.3,
        )
        llm_envelope = TrendLLMOutput.model_validate(raw_json)

        valid_trends: list[FoodTrend] = []
        for raw_item in llm_envelope.tren:
            try:
                valid_trends.append(FoodTrend.model_validate(raw_item))
            except Exception as exc:
                logger.warning("Satu item tren kuliner dilewati karena tidak valid: %s", exc)

        if not valid_trends:
            raise ValueError("Tidak ada item tren kuliner valid yang berhasil diparsing.")

        report = TrendReport(
            wilayah=target_region,
            tanggal=today_str,
            ringkasan_tren=(llm_envelope.ringkasan_tren or "").strip(),
            tren=valid_trends[:5],
            sumber=citations,
            status_data="Live Data",
            is_offline_cache=False,
        )
        save_market_trend_cache(
            kind=KIND_TREND,
            tanggal=today_str,
            wilayah=target_region,
            payload=report.model_dump(mode="json"),
        )
        return report

    except Exception as exc:
        logger.error("Fitur 2 (Tren Makanan) gagal, mencoba fallback cache: %s", exc)
        cached = get_latest_market_trend_cache(kind=KIND_TREND, wilayah=target_region)
        if cached is not None:
            payload, cached_at = cached
            report = TrendReport.model_validate(payload)
            report.status_data = "Offline Data"
            report.is_offline_cache = True
            report.cached_at = cached_at
            return report

        # Fallback terakhir bila database belum memiliki riwayat cache
        placeholder_trend = FoodTrend(
            nama_tren="Data Tren Kuliner Sementara Tidak Tersedia",
            kategori="lainnya",
            tingkat_popularitas="sedang",
            deskripsi="Layanan pencarian tren kuliner sedang offline dan belum ada cache 24 jam terakhir.",
            relevansi_bakso_lintang="Fokuskan operasional pada menu andalan dan kontrol kualitas porsi harian.",
            saran_aksi="Lakukan pembaruan manual radar tren setelah koneksi layanan kembali pulih.",
            kata_kunci=["offline"],
            sumber_berita=[],
        )
        return TrendReport(
            wilayah=target_region,
            tanggal=today_str,
            ringkasan_tren="Radar tren kuliner sedang dalam mode luring (Offline Data).",
            tren=[placeholder_trend],
            sumber=[],
            status_data="Offline Data",
            is_offline_cache=True,
        )