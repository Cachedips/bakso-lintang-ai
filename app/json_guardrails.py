"""Parsing, normalisasi, dan validasi JSON output mentah Gemini untuk Supabase & API."""
from __future__ import annotations

import logging
from typing import Any, Optional

from app.config import today_wib_str
from app.gemini_client import extract_json_object
from app.price_service import build_validated_price_list
from app.schemas import (
    ExecutiveSummary,
    FoodTrend,
    PriceLLMOutput,
    PriceReport,
    Recommendation,
    SourceCitation,
    TrendReport,
)

logger = logging.getLogger(__name__)


def _as_dict(raw_output: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_output, dict):
        return raw_output
    return extract_json_object(raw_output)


def parse_and_validate_price_json(
    raw_output: str | dict[str, Any],
    *,
    wilayah: str = "Jawa Timur",
    tanggal: Optional[str] = None,
    citations: Optional[list[SourceCitation]] = None,
    status_data: str = "Live Data",
    is_offline_cache: bool = False,
) -> PriceReport:
    """Mem-parsing & memvalidasi output mentah Gemini untuk Tren Harga Komoditas."""
    data = _as_dict(raw_output)
    raw_list = data.get("komoditas") or data.get("items") or data.get("harga_komoditas")
    normalized_envelope = {
        "ringkasan_pasar": data.get("ringkasan_pasar") or data.get("ringkasan") or "",
        "komoditas": raw_list,
    }
    envelope = PriceLLMOutput.model_validate(normalized_envelope)
    items = build_validated_price_list(envelope.komoditas)
    unverified = sum(1 for item in items if item.status_validasi == "Perlu verifikasi")

    return PriceReport(
        wilayah=wilayah,
        tanggal=tanggal or today_wib_str(),
        ringkasan_pasar=(envelope.ringkasan_pasar or "").strip(),
        komoditas=items,
        jumlah_perlu_verifikasi=unverified,
        sumber=citations or [],
        status_data=status_data,  # type: ignore[arg-type]
        is_offline_cache=is_offline_cache,
    )


def parse_and_validate_trend_json(
    raw_output: str | dict[str, Any],
    *,
    wilayah: str = "Jawa Timur",
    tanggal: Optional[str] = None,
    citations: Optional[list[SourceCitation]] = None,
    status_data: str = "Live Data",
    is_offline_cache: bool = False,
) -> TrendReport:
    """Mem-parsing & memvalidasi output mentah Gemini untuk Tren Kuliner."""
    data = _as_dict(raw_output)
    raw_trends = data.get("tren") or data.get("trends") or data.get("tren_kuliner")
    if not isinstance(raw_trends, list) or not raw_trends:
        raise ValueError("Field 'tren' pada output Gemini harus berupa list non-kosong.")

    valid_trends: list[FoodTrend] = []
    for item in raw_trends:
        if isinstance(item, dict):
            valid_trends.append(FoodTrend.model_validate(item))

    if not valid_trends:
        raise ValueError("Tidak ada item tren kuliner yang lolos validasi skema.")

    ringkasan = data.get("ringkasan_tren") or data.get("ringkasan") or ""
    return TrendReport(
        wilayah=wilayah,
        tanggal=tanggal or today_wib_str(),
        ringkasan_tren=str(ringkasan).strip(),
        tren=valid_trends,
        sumber=citations or [],
        status_data=status_data,  # type: ignore[arg-type]
        is_offline_cache=is_offline_cache,
    )


def parse_and_validate_summary_json(
    raw_output: str | dict[str, Any],
    *,
    catatan_data: Optional[list[str]] = None,
    status_data: str = "Live Data",
    is_offline_cache: bool = False,
) -> ExecutiveSummary:
    """Mem-parsing & memvalidasi output mentah Gemini untuk Executive Summary (3 rekomendasi)."""
    data = _as_dict(raw_output)
    ringkasan_raw = (
        data.get("ringkasan_eksekutif")
        or data.get("ringkasan")
        or data.get("executive_summary")
        or ""
    )
    recs_raw = (
        data.get("rekomendasi")
        or data.get("rekomendasi_tindakan")
        or data.get("action_items")
        or []
    )

    if not isinstance(recs_raw, list):
        recs_raw = []

    recs: list[Recommendation] = []
    for item in recs_raw:
        if isinstance(item, dict):
            mapped_item = {
                "judul": item.get("judul") or item.get("title") or "Tindakan Operasional",
                "aksi": item.get("aksi") or item.get("action") or "",
                "alasan": item.get("alasan") or item.get("reason") or "Berdasarkan data harian & pasar.",
                "prioritas": item.get("prioritas") or item.get("priority") or "sedang",
            }
            try:
                recs.append(Recommendation.model_validate(mapped_item))
            except Exception as exc:
                logger.warning("Item rekomendasi diabaikan karena tidak valid: %s", exc)

    recs = recs[:3]
    while len(recs) < 3:
        recs.append(
            Recommendation(
                judul="Pantau Stok & Harga Harian",
                aksi="Cek sisa stok bahan utama dan konfirmasi harga pasar sebelum belanja.",
                alasan="Melengkapi rekomendasi ringkasan eksekutif agar konsisten 3 poin.",
                prioritas="sedang",
            )
        )

    return ExecutiveSummary(
        ringkasan_eksekutif=str(ringkasan_raw).strip(),
        rekomendasi=recs,
        catatan_data=catatan_data or [],
        status_data=status_data,  # type: ignore[arg-type]
        is_offline_cache=is_offline_cache,
    )


def to_supabase_payload(model: PriceReport | TrendReport | ExecutiveSummary) -> dict[str, Any]:
    """Mengubah model tervalidasi menjadi dict JSON-serializable untuk Supabase."""
    return model.model_dump(mode="json")
