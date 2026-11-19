"""Lapisan persistensi Supabase dan pembacaan cache fallback 24 jam."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Optional

from supabase import Client, create_client

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_supabase_client() -> Optional[Client]:
    """Mengembalikan client Supabase jika kredensial tersedia di environment."""
    settings = get_settings()
    if not settings.supabase_url or not settings.supabase_key:
        logger.warning("SUPABASE_URL atau SUPABASE_KEY belum diatur; mode tanpa DB aktif.")
        return None
    try:
        return create_client(settings.supabase_url, settings.supabase_key)
    except Exception as exc:
        logger.error("Gagal inisialisasi Supabase client: %s", exc)
        return None


def _parse_iso_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        cleaned = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def save_market_trend_cache(
    *,
    kind: str,
    tanggal: str,
    wilayah: str,
    payload: dict[str, Any],
) -> None:
    """Menyimpan hasil Fitur 1 (price) atau Fitur 2 (trend) ke tabel market_trends."""
    client = get_supabase_client()
    if client is None:
        return
    try:
        client.table("market_trends").insert(
            {
                "kind": kind,
                "trend_date": tanggal,
                "region": wilayah,
                "payload": payload,
            }
        ).execute()
    except Exception as exc:
        logger.warning("Gagal menyimpan cache market_trends (%s): %s", kind, exc)


def get_latest_market_trend_cache(
    *,
    kind: str,
    wilayah: str,
    max_age_hours: Optional[int] = None,
) -> Optional[tuple[dict[str, Any], datetime]]:
    """Mengambil cache terbaru (maksimal 24 jam) untuk fallback Offline Data."""
    client = get_supabase_client()
    if client is None:
        return None

    ttl = max_age_hours if max_age_hours is not None else get_settings().cache_ttl_hours
    cutoff = datetime.now(timezone.utc) - timedelta(hours=ttl)

    try:
        res = (
            client.table("market_trends")
            .select("payload, created_at")
            .eq("kind", kind)
            .eq("region", wilayah)
            .gte("created_at", cutoff.isoformat())
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not res.data:
            # Fallback lintas wilayah jika wilayah spesifik belum punya cache
            res = (
                client.table("market_trends")
                .select("payload, created_at")
                .eq("kind", kind)
                .gte("created_at", cutoff.isoformat())
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
        if res.data:
            row = res.data[0]
            return row["payload"], _parse_iso_datetime(row.get("created_at"))
    except Exception as exc:
        logger.warning("Gagal membaca cache market_trends (%s): %s", kind, exc)

    return None


def save_executive_summary_cache(*, tanggal: str, payload: dict[str, Any]) -> None:
    """Menyimpan hasil Fitur 3 (Executive Summary) ke tabel executive_summaries."""
    client = get_supabase_client()
    if client is None:
        return
    try:
        client.table("executive_summaries").insert(
            {
                "summary_date": tanggal,
                "summary_text": payload.get("ringkasan_eksekutif", ""),
                "action_items": payload.get("rekomendasi", []),
                "payload": payload,
            }
        ).execute()
    except Exception as exc:
        logger.warning("Gagal menyimpan cache executive_summaries: %s", exc)


def get_latest_executive_summary_cache(
    *, max_age_hours: Optional[int] = None
) -> Optional[tuple[dict[str, Any], datetime]]:
    """Mengambil ringkasan eksekutif terbaru (maksimal 24 jam) untuk fallback."""
    client = get_supabase_client()
    if client is None:
        return None

    ttl = max_age_hours if max_age_hours is not None else get_settings().cache_ttl_hours
    cutoff = datetime.now(timezone.utc) - timedelta(hours=ttl)

    try:
        res = (
            client.table("executive_summaries")
            .select("payload, summary_text, action_items, created_at")
            .gte("created_at", cutoff.isoformat())
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if res.data:
            row = res.data[0]
            payload = row.get("payload") or {
                "ringkasan_eksekutif": row.get("summary_text", ""),
                "rekomendasi": row.get("action_items", []),
            }
            return payload, _parse_iso_datetime(row.get("created_at"))
    except Exception as exc:
        logger.warning("Gagal membaca cache executive_summaries: %s", exc)

    return None