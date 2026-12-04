"""Pipeline pembersihan data input harian staf/APOS sebelum DS, BOM, dan konteks AI."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

import pandas as pd

from app.schemas import ForecastDay, SalesForecastInput, parse_number


def _parse_iso_date(value: Any) -> Optional[date]:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
    return None


def clean_apos_daily_rows(raw_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Membersihkan baris input harian APOS dan mengembalikan (df_bersih, log_ditolak)."""
    cleaned_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            rejected_rows.append({"index": idx, "reason": "Baris bukan dictionary", "raw": row})
            continue

        tgl = _parse_iso_date(row.get("tanggal") or row.get("date"))
        menu = str(row.get("item_name") or row.get("menu") or row.get("nama_menu") or "").strip()
        porsi_raw = parse_number(row.get("porsi") if "porsi" in row else row.get("qty"))
        omzet_raw = parse_number(
            row.get("penjualan_rp") if "penjualan_rp" in row else row.get("omzet")
        )

        if tgl is None or not menu:
            rejected_rows.append({"index": idx, "reason": "Tanggal atau nama menu kosong", "raw": row})
            continue

        if (porsi_raw is not None and porsi_raw < 0) or (omzet_raw is not None and omzet_raw < 0):
            rejected_rows.append({"index": idx, "reason": "Nilai porsi/omzet negatif", "raw": row})
            continue

        porsi = max(0.0, float(porsi_raw)) if porsi_raw is not None else 0.0
        omzet = max(0.0, float(omzet_raw)) if omzet_raw is not None else 0.0

        dedup_key = (tgl.isoformat(), menu.lower())
        if dedup_key in seen_keys:
            rejected_rows.append({"index": idx, "reason": "Duplikasi tanggal + menu", "raw": row})
            continue
        seen_keys.add(dedup_key)

        cleaned_rows.append(
            {
                "tanggal": tgl,
                "item_name": menu,
                "porsi": porsi,
                "penjualan_rp": round(omzet, 2),
            }
        )

    columns = ["tanggal", "item_name", "porsi", "penjualan_rp"]
    return pd.DataFrame(cleaned_rows, columns=columns), rejected_rows


def to_portion_map_for_bom(df_clean: pd.DataFrame, target_date: Optional[date] = None) -> dict[str, float]:
    """Menghasilkan peta {item_name: total_porsi} untuk input BOMEngine.calculate()."""
    if df_clean.empty:
        return {}
    sub = df_clean if target_date is None else df_clean[df_clean["tanggal"] == target_date]
    if sub.empty:
        return {}
    grouped = sub.groupby("item_name", as_index=True)["porsi"].sum()
    return {str(k): float(v) for k, v in grouped.items()}


def to_sales_forecast_input(df_clean: pd.DataFrame, catatan: Optional[str] = None) -> SalesForecastInput:
    """Mengagregasi data bersih harian menjadi SalesForecastInput untuk konteks prompt/API."""
    if df_clean.empty:
        raise ValueError("Data APOS bersih kosong; tidak dapat membentuk SalesForecastInput.")

    daily = (
        df_clean.groupby("tanggal", as_index=False)
        .agg(prediksi_penjualan_rp=("penjualan_rp", "sum"), prediksi_porsi=("porsi", "sum"))
        .sort_values("tanggal")
    )
    days = [
        ForecastDay(
            tanggal=row["tanggal"],
            prediksi_penjualan_rp=round(float(row["prediksi_penjualan_rp"]), 2),
            prediksi_porsi=int(round(float(row["prediksi_porsi"]))),
        )
        for _, row in daily.iterrows()
    ]
    return SalesForecastInput(forecast=days, catatan=catatan or "Agregasi input harian APOS.")
