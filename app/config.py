"""Konfigurasi aplikasi, daftar komoditas, dan batas rentang harga wajar."""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Final
from zoneinfo import ZoneInfo

from pydantic_settings import BaseSettings, SettingsConfigDict

# Enam bahan baku utama Bakso Lintang (urutan ini dipakai di seluruh output).
COMMODITIES: Final[tuple[str, ...]] = (
    "Daging Sapi",
    "Daging Ayam",
    "Cabai Rawit Merah",
    "Bawang Merah",
    "Bawang Putih",
    "Tepung Tapioka",
)

# Rentang harga wajar pasar per kilogram (Rupiah) — dipakai Range Validator Fitur 1.
PRICE_RANGES: Final[dict[str, tuple[int, int]]] = {
    "Daging Sapi": (90_000, 180_000),
    "Daging Ayam": (25_000, 60_000),
    "Cabai Rawit Merah": (15_000, 150_000),
    "Bawang Merah": (15_000, 80_000),
    "Bawang Putih": (20_000, 75_000),
    "Tepung Tapioka": (8_000, 25_000),
}

# Kata kunci untuk menormalkan nama komoditas dari output LLM ke nama baku.
# Urutan penting: pola yang lebih spesifik diperiksa lebih dulu.
COMMODITY_KEYWORDS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("Bawang Merah", ("bawang merah",)),
    ("Bawang Putih", ("bawang putih",)),
    ("Cabai Rawit Merah", ("rawit",)),
    ("Daging Sapi", ("sapi",)),
    ("Daging Ayam", ("ayam",)),
    ("Tepung Tapioka", ("tapioka", "kanji")),
)

KIND_PRICE: Final[str] = "price"
KIND_TREND: Final[str] = "trend"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = 60.0
    gemini_max_retries: int = 1

    supabase_url: str = ""
    supabase_key: str = ""

    cache_ttl_hours: int = 24
    region: str = "Jawa Timur"
    timezone: str = "Asia/Jakarta"
    log_level: str = "INFO"
    api_key: str = ""
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def now_wib() -> datetime:
    return datetime.now(ZoneInfo(get_settings().timezone))


def today_wib_str() -> str:
    return now_wib().strftime("%Y-%m-%d")
