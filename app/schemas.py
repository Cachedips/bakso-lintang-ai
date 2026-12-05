"""Skema Pydantic v2 untuk Fitur 1 (Harga), Fitur 2 (Tren), Fitur 3 (Summary) dan API."""
from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ArahTren = Literal["naik", "turun", "stabil"]
StatusValidasi = Literal["Valid", "Perlu verifikasi"]
StatusData = Literal["Live Data", "Offline Data"]
Level = Literal["tinggi", "sedang", "rendah"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Utilitas parsing angka gaya Indonesia ("Rp 135.000", "5,2%", "-3.5")
# --------------------------------------------------------------------------- #
_NULL_TOKENS = {"", "null", "none", "n/a", "na", "-", "tidak ditemukan", "tidak tersedia"}
_THOUSANDS_DOT = re.compile(r"^-?\d{1,3}(\.\d{3})+$")
_THOUSANDS_COMMA = re.compile(r"^-?\d{1,3}(,\d{3})+$")


def parse_number(value: Any, *, allow_thousands: bool = True) -> Optional[float]:
    """Ubah angka/string menjadi float. Mengembalikan None bila tidak dapat dipahami."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text in _NULL_TOKENS:
        return None
    text = re.sub(r"[^\d.,\-]", "", text)
    if not text or text in {"-", ".", ","}:
        return None
    if "." in text and "," in text:
        text = text.replace(".", "").replace(",", ".")
    elif allow_thousands and _THOUSANDS_DOT.match(text):
        text = text.replace(".", "")
    elif allow_thousands and _THOUSANDS_COMMA.match(text):
        text = text.replace(",", "")
    else:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


class SourceCitation(BaseModel):
    judul: str
    url: str


# --------------------------------------------------------------------------- #
# Fitur 1 — Harga Komoditas
# --------------------------------------------------------------------------- #
class CommodityPrice(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    nama_komoditas: str = Field(min_length=2)
    harga_per_kg: Optional[float] = None
    satuan: str = "kg"
    arah_tren: ArahTren = "stabil"
    persentase_perubahan: Optional[float] = None
    selisih_harga: Optional[float] = None
    ringkasan: str = ""
    sumber_berita: list[str] = Field(default_factory=list)
    status_validasi: StatusValidasi = "Perlu verifikasi"
    catatan_validasi: Optional[str] = None

    @field_validator("harga_per_kg", "selisih_harga", mode="before")
    @classmethod
    def _parse_money(cls, v: Any) -> Optional[float]:
        return parse_number(v)

    @field_validator("persentase_perubahan", mode="before")
    @classmethod
    def _parse_percent(cls, v: Any) -> Optional[float]:
        return parse_number(v, allow_thousands=False)

    @field_validator("harga_per_kg")
    @classmethod
    def _positive_price(cls, v: Optional[float]) -> Optional[float]:
        return None if v is not None and v <= 0 else v

    @field_validator("arah_tren", mode="before")
    @classmethod
    def _normalize_direction(cls, v: Any) -> str:
        if v is None:
            return "stabil"
        if isinstance(v, str):
            mapping = {
                "naik": "naik", "meningkat": "naik", "up": "naik", "rise": "naik",
                "turun": "turun", "menurun": "turun", "down": "turun", "fall": "turun",
                "stabil": "stabil", "tetap": "stabil", "flat": "stabil", "stable": "stabil",
            }
            key = v.strip().lower()
            if key in mapping:
                return mapping[key]
        raise ValueError("arah_tren harus salah satu dari: naik, turun, stabil")

    @field_validator("sumber_berita", mode="before")
    @classmethod
    def _coerce_sources(cls, v: Any) -> list[str]:
        return _to_str_list(v)

    @field_validator("ringkasan", mode="before")
    @classmethod
    def _coerce_summary(cls, v: Any) -> str:
        return "" if v is None else str(v)


class PriceLLMOutput(BaseModel):
    """Amplop keluaran mentah Gemini untuk Fitur 1 (item divalidasi satu per satu)."""

    model_config = ConfigDict(extra="ignore")

    ringkasan_pasar: Optional[str] = None
    komoditas: list[dict[str, Any]] = Field(min_length=1)


class PriceReport(BaseModel):
    wilayah: str
    tanggal: str
    ringkasan_pasar: str = ""
    komoditas: list[CommodityPrice]
    jumlah_perlu_verifikasi: int = 0
    sumber: list[SourceCitation] = Field(default_factory=list)
    status_data: StatusData = "Live Data"
    is_offline_cache: bool = False
    generated_at: datetime = Field(default_factory=_utcnow)
    cached_at: Optional[datetime] = None


# --------------------------------------------------------------------------- #
# Fitur 2 — Tren Makanan
# --------------------------------------------------------------------------- #
class FoodTrend(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    nama_tren: str = Field(min_length=3, max_length=150)
    kategori: str = "lainnya"
    tingkat_popularitas: Level
    deskripsi: str = Field(min_length=10)
    relevansi_bakso_lintang: str = Field(min_length=10)
    saran_aksi: str = Field(min_length=10)
    kata_kunci: list[str] = Field(default_factory=list)
    sumber_berita: list[str] = Field(default_factory=list)

    @field_validator("tingkat_popularitas", mode="before")
    @classmethod
    def _lower_level(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("kata_kunci", "sumber_berita", mode="before")
    @classmethod
    def _coerce_lists(cls, v: Any) -> list[str]:
        return _to_str_list(v)

    @field_validator("kategori", mode="before")
    @classmethod
    def _coerce_category(cls, v: Any) -> str:
        return "lainnya" if v is None else str(v)


class TrendLLMOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ringkasan_tren: Optional[str] = None
    tren: list[dict[str, Any]] = Field(min_length=1)


class TrendReport(BaseModel):
    wilayah: str
    tanggal: str
    ringkasan_tren: str = ""
    tren: list[FoodTrend] = Field(min_length=1)
    sumber: list[SourceCitation] = Field(default_factory=list)
    status_data: StatusData = "Live Data"
    is_offline_cache: bool = False
    generated_at: datetime = Field(default_factory=_utcnow)
    cached_at: Optional[datetime] = None


# --------------------------------------------------------------------------- #
# Input Data Science & Fitur 3 — Executive Summary
# --------------------------------------------------------------------------- #
class ForecastDay(BaseModel):
    tanggal: date
    prediksi_penjualan_rp: float = Field(ge=0)
    prediksi_porsi: Optional[int] = Field(default=None, ge=0)


class SalesForecastInput(BaseModel):
    """Ringkasan prediksi penjualan H+1 s/d H+7 dari tim Data Science."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "forecast": [
                    {"tanggal": "2026-11-20", "prediksi_penjualan_rp": 2450000, "prediksi_porsi": 98},
                    {"tanggal": "2026-11-21", "prediksi_penjualan_rp": 2900000, "prediksi_porsi": 116},
                    {"tanggal": "2026-11-22", "prediksi_penjualan_rp": 3300000, "prediksi_porsi": 132},
                    {"tanggal": "2026-11-23", "prediksi_penjualan_rp": 2300000, "prediksi_porsi": 92},
                    {"tanggal": "2026-11-24", "prediksi_penjualan_rp": 2250000, "prediksi_porsi": 90},
                    {"tanggal": "2026-11-25", "prediksi_penjualan_rp": 2350000, "prediksi_porsi": 94},
                    {"tanggal": "2026-11-26", "prediksi_penjualan_rp": 2500000, "prediksi_porsi": 100},
                ],
                "catatan": "Model Prophet, MAPE validasi 11%.",
            }
        }
    )

    forecast: list[ForecastDay] = Field(min_length=1, max_length=14)
    catatan: Optional[str] = None


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    judul: str = Field(min_length=3, max_length=150)
    aksi: str = Field(min_length=10)
    alasan: str = Field(min_length=10)
    prioritas: Level = "sedang"

    @field_validator("prioritas", mode="before")
    @classmethod
    def _lower_priority(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class SummaryLLMOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ringkasan_eksekutif: str
    rekomendasi: list[Recommendation]


class ExecutiveSummary(BaseModel):
    ringkasan_eksekutif: str
    rekomendasi: list[Recommendation] = Field(min_length=3, max_length=3)
    catatan_data: list[str] = Field(default_factory=list)
    status_data: StatusData = "Live Data"
    is_offline_cache: bool = False
    generated_at: datetime = Field(default_factory=_utcnow)
    cached_at: Optional[datetime] = None

    @field_validator("ringkasan_eksekutif")
    @classmethod
    def _limit_paragraphs(cls, v: str) -> str:
        parts = [p.strip() for p in re.split(r"\n\s*\n", v.strip()) if p.strip()]
        if not parts:
            raise ValueError("ringkasan_eksekutif tidak boleh kosong")
        if len(parts) > 2:
            parts = [parts[0], " ".join(parts[1:])]
        text = "\n\n".join(parts)
        if len(text) < 40:
            raise ValueError("ringkasan_eksekutif terlalu pendek")
        return text


# --------------------------------------------------------------------------- #
# Data Science Forecast (Safira) & BOM Engine (Aftita)
# --------------------------------------------------------------------------- #
QuantityCol = Literal["forecast_rounded", "forecast_safe_stock", "forecast"]


class MenuForecastItem(BaseModel):
    forecast_date: date
    menu_id: Optional[str] = None
    menu_code: Optional[str] = None
    item_name: str
    model_used: str = "SARIMA"
    forecast: float = Field(ge=0)
    forecast_rounded: int = Field(ge=0)
    forecast_safe_stock: int = Field(ge=0)
    ci_lower: float = Field(ge=0)
    ci_upper: float = Field(ge=0)
    estimated_sales_rp: float = Field(default=0.0, ge=0)


class PredictSalesRequest(BaseModel):
    horizon: int = Field(default=7, ge=1, le=14)
    start_date: Optional[date] = None
    save_to_db: bool = True


class PredictSalesResponse(BaseModel):
    run_id: Optional[str] = None
    run_date: str
    horizon: int = 7
    model_version: str = "SARIMA"
    daily_totals: list[ForecastDay] = Field(default_factory=list)
    menu_forecasts: list[MenuForecastItem] = Field(default_factory=list)
    weekly_summary: list[dict[str, Any]] = Field(default_factory=list)
    saved_to_db: bool = False
    generated_at: datetime = Field(default_factory=_utcnow)


class BOMItemOutput(BaseModel):
    ingredient_code: str
    ingredient_id: str
    name: str
    base_unit: str
    kebutuhan_kotor: float
    min_stock_gram: float
    total_target_stok: float
    sisa_stok: float
    kebutuhan_netto: float
    jumlah_pembelian: int
    purchase_unit: str
    conversion_factor: float
    total_diterima: float
    estimated_price: Optional[float] = None
    estimasi_biaya: float


class CalculateBOMRequest(BaseModel):
    prediksi_porsi: Optional[dict[str, float]] = None
    sisa_stok: Optional[dict[str, Optional[float]]] = None
    target_date: Optional[date] = None
    quantity_col: QuantityCol = "forecast_rounded"
    demand_factor: float = Field(default=1.0, ge=0.0, le=2.0)
    waste_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    save_to_db: bool = True


class BOMCalculationResponse(BaseModel):
    purchase_list_id: Optional[str] = None
    target_date: str
    status: str = "draft"
    ssot_version: str = "v3.0"
    parameters: dict[str, Any]
    summary: dict[str, Any]
    items: list[BOMItemOutput]
    saved_to_db: bool = False
    generated_at: datetime = Field(default_factory=_utcnow)


# --------------------------------------------------------------------------- #
# Request/Response API
# --------------------------------------------------------------------------- #
class SummaryRequest(BaseModel):
    forecast: SalesForecastInput
    harga: Optional[PriceReport] = None
    tren: Optional[TrendReport] = None


class PipelineRequest(BaseModel):
    forecast: Optional[SalesForecastInput] = None
    horizon: int = Field(default=7, ge=1, le=14)
    demand_factor: float = Field(default=1.0, ge=0.0, le=2.0)
    waste_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    save_to_db: bool = True


class PipelineResponse(BaseModel):
    status_data: StatusData
    forecast: Optional[PredictSalesResponse] = None
    bom: Optional[BOMCalculationResponse] = None
    harga: Optional[PriceReport] = None
    tren: Optional[TrendReport] = None
    ringkasan: Optional[ExecutiveSummary] = None
    errors: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=_utcnow)
