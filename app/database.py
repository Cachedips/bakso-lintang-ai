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


def save_forecast_run_and_items(
    *,
    run_date: str,
    horizon_days: int,
    model_name: str,
    menu_forecasts: list[dict[str, Any]],
    notes: Optional[str] = None,
) -> tuple[Optional[str], bool]:
    """Menyimpan metadata run ke `forecast_runs` dan detail prediksi ke `menu_forecasts`."""
    client = get_supabase_client()
    if client is None:
        return None, False

    run_id: Optional[str] = None
    try:
        run_res = (
            client.table("forecast_runs")
            .insert(
                {
                    "run_date": run_date,
                    "horizon_days": horizon_days,
                    "model_name": model_name,
                    "status": "completed",
                    "notes": notes,
                }
            )
            .execute()
        )
        if run_res.data and isinstance(run_res.data, list):
            raw_id = run_res.data[0].get("id")
            if raw_id is not None:
                run_id = str(raw_id)

        rows_to_insert = []
        for item in menu_forecasts:
            row = {
                "forecast_date": str(item["forecast_date"]),
                "menu_id": item.get("menu_id"),
                "menu_code": item.get("menu_code"),
                "item_name": item["item_name"],
                "model_used": item.get("model_used", model_name),
                "forecast": item["forecast"],
                "forecast_rounded": item["forecast_rounded"],
                "forecast_safe_stock": item["forecast_safe_stock"],
                "ci_lower": item["ci_lower"],
                "ci_upper": item["ci_upper"],
                "estimated_sales_rp": item.get("estimated_sales_rp", 0.0),
            }
            if run_id is not None:
                row["forecast_run_id"] = run_id
            rows_to_insert.append(row)

        if rows_to_insert:
            client.table("menu_forecasts").insert(rows_to_insert).execute()

        return run_id, True
    except Exception as exc:
        logger.warning("Gagal menyimpan hasil forecast ke Supabase: %s", exc)
        return run_id, False


def get_latest_ingredient_stocks() -> Optional[dict[str, float]]:
    """Membaca sisa stok bahan baku terbaru dari Supabase (`ingredient_stocks` atau `ingredients`)."""
    client = get_supabase_client()
    if client is None:
        return None

    # Prioritas 1: tabel `ingredient_stocks` (riwayat input stok malam)
    try:
        res = (
            client.table("ingredient_stocks")
            .select("ingredient_id, remaining_stock, stock_gram, created_at")
            .order("created_at", desc=True)
            .limit(100)
            .execute()
        )
        if res.data:
            stocks: dict[str, float] = {}
            for row in res.data:
                ing_id = row.get("ingredient_id")
                if not ing_id or str(ing_id) in stocks:
                    continue
                qty = row.get("remaining_stock")
                if qty is None:
                    qty = row.get("stock_gram")
                if qty is not None:
                    stocks[str(ing_id)] = max(0.0, float(qty))
            if stocks:
                return stocks
    except Exception as exc:
        logger.debug("Tabel ingredient_stocks belum terbaca (%s), mencoba tabel ingredients.", exc)

    # Prioritas 2: kolom stok langsung di tabel `ingredients`
    try:
        res = (
            client.table("ingredients")
            .select("id, current_stock")
            .limit(100)
            .execute()
        )
        if res.data:
            stocks = {
                str(row["id"]): max(0.0, float(row["current_stock"]))
                for row in res.data
                if row.get("id") and row.get("current_stock") is not None
            }
            if stocks:
                return stocks
    except Exception as exc:
        logger.warning("Gagal membaca stok bahan baku dari Supabase: %s", exc)

    return None


def save_purchase_list_and_items(
    *,
    target_date: str,
    bom_result: dict[str, Any],
) -> tuple[Optional[str], bool]:
    """Menyimpan header ke `purchase_lists` dan rincian bahan ke `purchase_list_items`."""
    client = get_supabase_client()
    if client is None:
        return None, False

    purchase_list_id: Optional[str] = None
    params = bom_result.get("parameters", {})
    summary = bom_result.get("summary", {})
    try:
        header_res = (
            client.table("purchase_lists")
            .insert(
                {
                    "purchase_date": target_date,
                    "status": bom_result.get("status", "draft"),
                    "ssot_version": bom_result.get("ssot_version", "v3.0"),
                    "stock_mode": params.get("stock_mode", "opsi_a_fallback"),
                    "demand_factor": params.get("demand_factor_applied", 1.0),
                    "total_ingredients": summary.get("total_ingredients", 0),
                    "items_to_buy": summary.get("items_to_buy", 0),
                    "total_estimated_cost": summary.get("total_estimasi_biaya", 0.0),
                }
            )
            .execute()
        )
        if header_res.data and isinstance(header_res.data, list):
            raw_id = header_res.data[0].get("id")
            if raw_id is not None:
                purchase_list_id = str(raw_id)

        item_rows = []
        for item in bom_result.get("items", []):
            row = {
                "ingredient_id": item["ingredient_id"],
                "ingredient_code": item["ingredient_code"],
                "ingredient_name": item["name"],
                "base_unit": item["base_unit"],
                "gross_needed": item["kebutuhan_kotor"],
                "min_stock_gram": item["min_stock_gram"],
                "remaining_stock": item["sisa_stok"],
                "net_needed": item["kebutuhan_netto"],
                "purchase_qty": item["jumlah_pembelian"],
                "purchase_unit": item["purchase_unit"],
                "total_received": item["total_diterima"],
                "estimated_price": item["estimated_price"],
                "estimated_cost": item["estimasi_biaya"],
            }
            if purchase_list_id is not None:
                row["purchase_list_id"] = purchase_list_id
            item_rows.append(row)

        if item_rows:
            client.table("purchase_list_items").insert(item_rows).execute()

        return purchase_list_id, True
    except Exception as exc:
        logger.warning("Gagal menyimpan purchase_lists ke Supabase: %s", exc)
        return purchase_list_id, False