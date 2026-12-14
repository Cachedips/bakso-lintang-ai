"""Fitur 3: Executive AI Summary Aggregator untuk Dasbor Owner."""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from app.config import today_wib_str
from app.database import get_latest_executive_summary_cache, save_executive_summary_cache
from app.gemini_client import generate_structured_json
from app.price_service import fetch_commodity_prices
from app.prompts import SUMMARY_SYSTEM_PROMPT, build_summary_user_prompt
from app.schemas import (
    ExecutiveSummary,
    PriceReport,
    Recommendation,
    SalesForecastInput,
    SummaryLLMOutput,
    TrendReport,
)
from app.trend_service import fetch_culinary_trends

logger = logging.getLogger(__name__)


def _summarize_forecast(forecast_input: SalesForecastInput) -> dict[str, Any]:
    days = forecast_input.forecast
    if not days:
        return {
            "status": "Data proyeksi penjualan kosong",
            "total_prediksi_penjualan_rp": 0,
            "rata_rata_harian_rp": 0,
            "hari_puncak": None,
            "total_prediksi_porsi": 0,
        }
    total_rp = sum(d.prediksi_penjualan_rp for d in days)
    avg_rp = total_rp / len(days)
    peak_day = max(days, key=lambda d: d.prediksi_penjualan_rp)
    total_porsi = sum(d.prediksi_porsi for d in days if d.prediksi_porsi is not None)
    
    return {
        "jumlah_hari": len(days),
        "rentang_tanggal": f"{days[0].tanggal} s/d {days[-1].tanggal}",
        "total_prediksi_penjualan_rp": round(total_rp),
        "rata_rata_harian_rp": round(avg_rp),
        "total_prediksi_porsi": total_porsi if total_porsi > 0 else None,
        "hari_puncak": {
            "tanggal": str(peak_day.tanggal),
            "prediksi_penjualan_rp": round(peak_day.prediksi_penjualan_rp),
            "prediksi_porsi": peak_day.prediksi_porsi,
        },
        "catatan_model_ds": forecast_input.catatan,
    }


def _collect_data_notes(
    harga: Optional[PriceReport],
    tren: Optional[TrendReport],
) -> list[str]:
    notes: list[str] = []
    if harga is None:
        notes.append("Data harga bahan pokok tidak disertakan.")
    else:
        if harga.is_offline_cache or harga.status_data == "Offline Data":
            notes.append("Data harga bahan pokok menggunakan cache terakhir (Offline Data).")
        if harga.jumlah_perlu_verifikasi > 0:
            notes.append(
                f"Terdapat {harga.jumlah_perlu_verifikasi} komoditas bertanda 'Perlu verifikasi'."
            )

    if tren is None:
        notes.append("Data radar tren kuliner tidak disertakan.")
    elif tren.is_offline_cache or tren.status_data == "Offline Data":
        notes.append("Data radar tren kuliner menggunakan cache terakhir (Offline Data).")

    return notes


def build_executive_summary(
    *,
    forecast: SalesForecastInput,
    harga: Optional[PriceReport] = None,
    tren: Optional[TrendReport] = None,
    auto_fetch_missing: bool = True,
) -> ExecutiveSummary:
    """Menyusun ringkasan eksekutif bisnis dari gabungan DS, Harga, dan Tren Makanan."""
    today_str = today_wib_str()

    price_report = harga if harga is not None else (fetch_commodity_prices() if auto_fetch_missing else None)
    trend_report = tren if tren is not None else (fetch_culinary_trends() if auto_fetch_missing else None)
    data_notes = _collect_data_notes(price_report, trend_report)

    aggregator_payload = {
        "tanggal_laporan": today_str,
        "prediksi_penjualan_ds": _summarize_forecast(forecast),
        "harga_komoditas": (
            {
                "status_data": price_report.status_data,
                "ringkasan_pasar": price_report.ringkasan_pasar,
                "komoditas": [
                    c.model_dump(
                        include={
                            "nama_komoditas",
                            "harga_per_kg",
                            "arah_tren",
                            "persentase_perubahan",
                            "status_validasi",
                            "ringkasan",
                        }
                    )
                    for c in price_report.komoditas
                ],
            }
            if price_report
            else None
        ),
        "tren_kuliner": (
            {
                "status_data": trend_report.status_data,
                "ringkasan_tren": trend_report.ringkasan_tren,
                "tren": [
                    t.model_dump(
                        include={
                            "nama_tren",
                            "kategori",
                            "tingkat_popularitas",
                            "relevansi_bakso_lintang",
                            "saran_aksi",
                        }
                    )
                    for t in trend_report.tren
                ],
            }
            if trend_report
            else None
        ),
        "catatan_keterbatasan_data": data_notes,
    }

    try:
        raw_json, _ = generate_structured_json(
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            user_prompt=build_summary_user_prompt(
                json.dumps(aggregator_payload, ensure_ascii=False, indent=2)
            ),
            use_search_grounding=False,
            temperature=0.3,
        )
        llm_out = SummaryLLMOutput.model_validate(raw_json)
        recs = llm_out.rekomendasi[:3]
        while len(recs) < 3:
            recs.append(
                Recommendation(
                    judul="Pantau Stok Harian",
                    aksi="Sesuaikan belanja bahan baku subuh dengan kebutuhan netto sistem.",
                    alasan="Menjaga efisiensi modal kerja dan mencegah bahan terbuang.",
                    prioritas="sedang",
                )
            )

        summary = ExecutiveSummary(
            ringkasan_eksekutif=llm_out.ringkasan_eksekutif,
            rekomendasi=recs,
            catatan_data=data_notes,
            status_data="Live Data",
            is_offline_cache=False,
        )
        save_executive_summary_cache(
            tanggal=today_str,
            payload=summary.model_dump(mode="json"),
        )
        return summary

    except Exception as exc:
        logger.error("Fitur 3 (Executive Summary) gagal, mencoba fallback cache: %s", exc)
        cached = get_latest_executive_summary_cache()
        if cached is not None:
            payload, cached_at = cached
            summary = ExecutiveSummary.model_validate(payload)
            summary.status_data = "Offline Data"
            summary.is_offline_cache = True
            summary.cached_at = cached_at
            summary.catatan_data = list(set(summary.catatan_data + data_notes))
            return summary

        # Fallback deterministik berbasis angka DS jika Gemini & DB cache sama-sama tidak tersedia
        fc = _summarize_forecast(forecast)
        fallback_text = (
            f"Proyeksi penjualan untuk periode {fc['rentang_tanggal']} diperkirakan mencapai "
            f"Rp{fc['total_prediksi_penjualan_rp']:,} dengan rata-rata Rp{fc['rata_rata_harian_rp']:,} per hari, "
            f"dan puncak penjualan diprediksi terjadi pada {fc['hari_puncak']['tanggal']}.\n\n"
            "Layanan ringkasan AI sedang berjalan pada mode luring (Offline Data), sehingga narasi "
            "analitik pasar otomatis belum dapat diperbarui. Gunakan daftar belanja netto sebagai acuan utama."
        )
        return ExecutiveSummary(
            ringkasan_eksekutif=fallback_text,
            rekomendasi=[
                Recommendation(
                    judul="Amankan Stok Hari Puncak",
                    aksi=f"Siapkan kapasitas bahan baku ekstra menjelang tanggal {fc['hari_puncak']['tanggal']}.",
                    alasan="Prediksi penjualan tertinggi minggu ini jatuh pada tanggal tersebut.",
                    prioritas="tinggi",
                ),
                Recommendation(
                    judul="Verifikasi Harga Pasar Manual",
                    aksi="Cek harga komoditas utama langsung ke pemasok sebelum belanja subuh.",
                    alasan="Data pembaruan harga otomatis sedang dalam status Offline Data.",
                    prioritas="sedang",
                ),
                Recommendation(
                    judul="Disiplin Input Sisa Stok Malam",
                    aksi="Pastikan staf dapur mencatat sisa stok fisik sebelum pukul 22.00 WIB.",
                    alasan="Menjaga akurasi kalkulasi kebutuhan belanja bersih harian.",
                    prioritas="sedang",
                ),
            ],
            catatan_data=data_notes + ["Ringkasan dibuat dari fallback lokal karena API AI offline."],
            status_data="Offline Data",
            is_offline_cache=True,
        )