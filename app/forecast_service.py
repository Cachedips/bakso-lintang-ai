"""Layanan Data Science Forecasting H+1 s/d H+7 menggunakan model SARIMA/SARIMAX Safira."""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from app.config import now_wib, today_wib_str
from app.database import save_forecast_run_and_items
from app.schemas import (
    ForecastDay,
    MenuForecastItem,
    PredictSalesResponse,
    QuantityCol,
    SalesForecastInput,
)

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
MODELS_PATH = APP_DIR / "models" / "sarimax_models.joblib"
ENSEMBLE_MODELS_PATH = APP_DIR / "models" / "ai_ensemble_models.joblib"
MODEL_COMPARISON_PATH = APP_DIR / "models" / "model_comparison.json"
MENUS_CSV = DATA_DIR / "seed" / "menus.csv"
FALLBACK_FORECAST_CSV = DATA_DIR / "forecast_7_days.csv"
FORECAST_WEEKLY_V4_CSV = DATA_DIR / "forecast_weekly_v4.csv"
INACTIVE_ZERO_DAYS_THRESHOLD = 180

# Hari Libur Nasional Indonesia Tahun 2026 (sinkron dengan lintang-bakso/src/preprocessing.py)
INDONESIA_HOLIDAYS_2026 = frozenset({
    "2026-01-01",  # Tahun Baru 2026
    "2026-01-16",  # Isra Mikraj
    "2026-02-17",  # Tahun Baru Imlek 2577
    "2026-03-19",  # Hari Suci Nyepi
    "2026-03-21",  # Idulfitri 1447H Hari 1
    "2026-03-22",  # Idulfitri 1447H Hari 2
    "2026-04-03",  # Wafat Yesus Kristus
    "2026-04-05",  # Paskah
    "2026-05-01",  # Hari Buruh Internasional
    "2026-05-14",  # Kenaikan Yesus Kristus
    "2026-05-27",  # Iduladha 1447H
    "2026-05-31",  # Waisak 2570 BE
    "2026-06-01",  # Hari Lahir Pancasila
    "2026-06-16",  # 1 Muharam 1448H
    "2026-08-17",  # Kemerdekaan RI
    "2026-08-25",  # Maulid Nabi Muhammad SAW
    "2026-12-25",  # Hari Raya Natal
})

# V2: 6 dummy hari (drop_first -> Friday sebagai referensi) + is_holiday, tanpa is_weekend & is_open
EXOG_FEATURE_COLUMNS_V2: list[str] = [
    "day_Monday",
    "day_Saturday",
    "day_Sunday",
    "day_Thursday",
    "day_Tuesday",
    "day_Wednesday",
    "is_holiday",
]


def build_exog_matrix(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Membentuk matriks fitur eksogen SARIMAX V2 (identik dengan lintang-bakso/src/preprocessing.py)."""
    idx = pd.DatetimeIndex(dates)
    exog_df = pd.DataFrame(index=idx)
    exog_df["is_holiday"] = idx.strftime("%Y-%m-%d").isin(INDONESIA_HOLIDAYS_2026).astype(int)

    day_names = idx.day_name()
    for d in ["Monday", "Saturday", "Sunday", "Thursday", "Tuesday", "Wednesday"]:
        exog_df[f"day_{d}"] = (day_names == d).astype(int)

    return exog_df[EXOG_FEATURE_COLUMNS_V2]


LAG_FEATURE_COLUMNS: list[str] = ["lag_1", "lag_7", "rolling_mean_7"]
ENSEMBLE_FEATURE_COLUMNS: list[str] = EXOG_FEATURE_COLUMNS_V2 + LAG_FEATURE_COLUMNS


def build_ml_features_for_series(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Membentuk matriks fitur kalender V2 (tanpa is_weekend) + fitur lag untuk ML/DL."""
    s = series.astype(float)
    exog = build_exog_matrix(pd.DatetimeIndex(s.index))
    features = exog.copy()
    features["lag_1"] = s.shift(1)
    features["lag_7"] = s.shift(7)
    features["rolling_mean_7"] = s.shift(1).rolling(window=7, min_periods=1).mean()

    valid_mask = features.notna().all(axis=1) & s.notna()
    return features.loc[valid_mask, ENSEMBLE_FEATURE_COLUMNS], s.loc[valid_mask]


def forecast_ml_recursive(
    model: Any,
    history: list[float],
    forecast_dates: list[date],
) -> np.ndarray:
    """Melakukan prediksi rekursif multi-horizon menggunakan fitur kalender V2 + lag."""
    exog_future = build_exog_matrix(pd.DatetimeIndex(forecast_dates))
    buf = [float(v) for v in history]
    preds: list[float] = []

    for idx in range(len(forecast_dates)):
        lag_1 = buf[-1] if len(buf) >= 1 else 0.0
        lag_7 = buf[-7] if len(buf) >= 7 else lag_1
        rolling_mean_7 = float(np.mean(buf[-7:])) if buf else 0.0

        row = {
            **exog_future.iloc[idx].to_dict(),
            "lag_1": lag_1,
            "lag_7": lag_7,
            "rolling_mean_7": rolling_mean_7,
        }
        x_step = pd.DataFrame([row], columns=ENSEMBLE_FEATURE_COLUMNS)
        pred = max(0.0, float(model.predict(x_step)[0]))
        preds.append(pred)
        buf.append(pred)

    return np.asarray(preds, dtype=float)


def count_trailing_zeros(series: pd.Series) -> int:
    """Menghitung jumlah hari nol berturut-turut di akhir series (deteksi menu mati >= 180 hari)."""
    vals = pd.Series(series).dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return 0
    nz = np.where(vals > 0)[0]
    if len(nz) == 0:
        return int(len(vals))
    return int(len(vals) - 1 - int(nz[-1]))


def croston_sba_forecast(series: pd.Series, horizon: int = 7, alpha: float = 0.1) -> np.ndarray:
    """Croston SBA V4 dengan obsolescence decay (identik dengan lintang-bakso/src/evaluation.py)."""
    vals = pd.Series(series).dropna().to_numpy(dtype=float)
    nz = np.where(vals > 0)[0]
    if len(nz) == 0:
        return np.zeros(horizon, dtype=float)

    intervals = np.diff(np.concatenate(([-1], nz))).astype(float)
    sizes = vals[nz].astype(float)

    z = float(sizes[0])
    p = float(intervals[1]) if (nz[0] == 0 and len(intervals) > 1) else float(intervals[0])

    for i in range(1, len(sizes)):
        z = alpha * sizes[i] + (1.0 - alpha) * z
        p = alpha * intervals[i] + (1.0 - alpha) * p

    trailing_zeros = float(len(vals) - 1 - int(nz[-1]))
    obsolescence_decay = (1.0 - alpha) ** max(0.0, trailing_zeros - p)
    demand_rate = (1.0 - alpha / 2.0) * (z / p if p > 0.0 else 0.0) * obsolescence_decay
    return np.full(horizon, max(0.0, float(demand_rate)), dtype=float)


def _load_v4_quantile_metadata(
    weekly_csv: Path = FORECAST_WEEKLY_V4_CSV,
) -> dict[str, dict[str, Any]]:
    """Memuat metadata kuantil P80/P90 mingguan dari forecast_weekly_v4.csv jika tersedia."""
    if not weekly_csv.exists():
        return {}
    try:
        df = pd.read_csv(weekly_csv)
    except Exception as exc:
        logger.debug("Gagal membaca %s: %s", weekly_csv, exc)
        return {}
    meta: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        name = str(row.get("item_name", "")).strip()
        if not name:
            continue
        w_mean = float(row.get("weekly_forecast_mean_raw", 0.0) or 0.0)
        w_p80 = float(row.get("weekly_p80_raw", w_mean) or w_mean)
        w_p90 = float(row.get("weekly_p90_raw", w_p80) or w_p80)
        meta[name] = {
            "p80_daily_uplift": max(0.0, (w_p80 - w_mean) / 7.0),
            "p90_daily_uplift": max(0.0, (w_p90 - w_mean) / 7.0),
            "weekly_p80_ceil_ref": int(row.get("weekly_p80_ceil", int(np.ceil(w_p80)))),
            "weekly_p90_ceil_ref": int(row.get("weekly_p90_ceil", int(np.ceil(w_p90)))),
            "is_inactive": bool(row.get("is_inactive", False)),
        }
    return meta


def _load_menu_metadata(menus_csv: Path = MENUS_CSV) -> dict[str, dict[str, str]]:
    """Memuat pemetaan nama menu -> {menu_id, menu_code} dari menus.csv."""
    if not menus_csv.exists():
        return {}
    df = pd.read_csv(menus_csv)
    mapping: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        mapping[name] = {
            "menu_id": str(row.get("id", "")).strip(),
            "menu_code": str(row.get("code", "")).strip(),
        }
    return mapping


def load_sarimax_bundle(models_path: Path = MODELS_PATH) -> dict[str, dict[str, Any]]:
    """Memuat bundle model SARIMA/SARIMAX terlatih dari disk."""
    if not models_path.exists():
        raise FileNotFoundError(f"File model SARIMAX tidak ditemukan di {models_path}")
    return joblib.load(models_path)


def load_ensemble_bundle(
    ensemble_path: Path = ENSEMBLE_MODELS_PATH,
    comparison_path: Path = MODEL_COMPARISON_PATH,
) -> Optional[dict[str, Any]]:
    """Memuat bundle model ML/DL & bobot ensemble; mengembalikan None jika belum tersedia."""
    if not ensemble_path.exists():
        return None
    try:
        ens_bundle: dict[str, Any] = joblib.load(ensemble_path)
    except Exception as exc:
        logger.warning("Gagal memuat ai_ensemble_models.joblib (%s), fallback ke SARIMAX murni.", exc)
        return None

    if comparison_path.exists():
        try:
            comp = json.loads(comparison_path.read_text(encoding="utf-8"))
            weights = comp.get("ensemble_weights", {})
            if "sarimax" in weights and "ml" in weights:
                ens_bundle["sarimax_weight"] = float(weights["sarimax"])
                ens_bundle["ml_weight"] = float(weights["ml"])
            if comp.get("best_ml_model"):
                ens_bundle["best_ml_model"] = str(comp["best_ml_model"])
        except Exception as exc:
            logger.debug("Gagal membaca model_comparison.json (%s); memakai bobot dari joblib.", exc)

    return ens_bundle


def _predict_from_models(
    bundle: dict[str, dict[str, Any]],
    *,
    horizon: int,
    forecast_dates: list[date],
    menu_meta: dict[str, dict[str, str]],
    ensemble_bundle: Optional[dict[str, Any]] = None,
    quantile_meta: Optional[dict[str, dict[str, Any]]] = None,
) -> list[MenuForecastItem]:
    exog_future = build_exog_matrix(pd.DatetimeIndex(forecast_dates))
    ens_models = (ensemble_bundle or {}).get("models", {})
    default_best_ml = str((ensemble_bundle or {}).get("best_ml_model", "mlp"))
    w_sarimax = float((ensemble_bundle or {}).get("sarimax_weight", 0.5))
    w_ml = float((ensemble_bundle or {}).get("ml_weight", 0.5))
    q_meta_map = quantile_meta or {}

    items: list[MenuForecastItem] = []
    for item_name, entry in bundle.items():
        model_type = str(entry.get("model_type", "sarimax")).lower()
        avg_price = float(entry.get("avg_unit_price", 0.0) or 0.0)
        q_info = q_meta_map.get(item_name, {})
        p80_uplift = float(q_info.get("p80_daily_uplift", 0.0))

        if entry.get("is_inactive", False) or q_info.get("is_inactive", False):
            mean_fc = np.zeros(horizon, dtype=float)
            ci_low = np.zeros(horizon, dtype=float)
            ci_high = np.zeros(horizon, dtype=float)
            model_used = "Inactive-Zero"
        elif model_type == "croston_sba":
            rate = max(0.0, float(entry.get("croston_daily_rate", 0.0)))
            mean_fc = np.full(horizon, rate, dtype=float)
            ci_low = np.zeros(horizon, dtype=float)
            ci_high = np.clip(mean_fc + p80_uplift, 0.0, None)
            model_used = "Croston SBA"
        else:
            fitted = entry["fitted_results"]
            model_used = str(entry.get("preferred_model", "SARIMAX"))

            exog_names = entry.get("exog_columns") or getattr(
                getattr(fitted, "model", None), "exog_names", None
            )
            if exog_names:
                exog_for_model = exog_future[list(exog_names)]
                forecast_res = fitted.get_forecast(steps=horizon, exog=exog_for_model)
            else:
                forecast_res = fitted.get_forecast(steps=horizon)
            sarimax_mean = np.clip(np.asarray(forecast_res.predicted_mean, dtype=float), 0.0, None)

            ens_entry = ens_models.get(item_name) if isinstance(ens_models, dict) else None
            if ens_entry and not entry.get("skip_ensemble", False):
                best_key = str(ens_entry.get("best_ml_model", default_best_ml))
                ml_model = ens_entry.get(best_key)
                history_tail = ens_entry.get("history_tail", [])
                if ml_model is not None and history_tail:
                    ml_mean = forecast_ml_recursive(ml_model, history_tail, forecast_dates)
                    mean_fc = np.clip(w_sarimax * sarimax_mean + w_ml * ml_mean, 0.0, None)
                    model_used = "Hybrid-Ensemble"
                else:
                    mean_fc = sarimax_mean
            else:
                mean_fc = sarimax_mean

            conf_int = forecast_res.conf_int(alpha=0.05)
            ci_low = np.clip(np.asarray(conf_int.iloc[:, 0], dtype=float), 0.0, None)
            ci_high = np.clip(np.asarray(conf_int.iloc[:, 1], dtype=float), 0.0, None)

        meta = menu_meta.get(item_name, {})
        for idx, fc_date in enumerate(forecast_dates):
            val = float(mean_fc[idx])
            rounded = int(round(val))
            # Tidak melakukan ceil per hari untuk pembulatan produksi; gunakan kuantil P80 jika tersedia
            # sambil menjaga invarian safe_stock >= forecast.
            if val <= 0.0:
                safe_stock = 0
            elif p80_uplift > 0.0:
                safe_stock = max(int(round(val + p80_uplift)), int(np.ceil(val)))
            else:
                safe_stock = int(np.ceil(val))
            items.append(
                MenuForecastItem(
                    forecast_date=fc_date,
                    menu_id=meta.get("menu_id") or None,
                    menu_code=meta.get("menu_code") or None,
                    item_name=item_name,
                    model_used=model_used,
                    forecast=round(val, 2),
                    forecast_rounded=rounded,
                    forecast_safe_stock=safe_stock,
                    ci_lower=round(float(ci_low[idx]), 2),
                    ci_upper=round(float(ci_high[idx]), 2),
                    estimated_sales_rp=round(rounded * avg_price, 2),
                )
            )
    return items


def build_weekly_summary(
    menu_forecasts: list[MenuForecastItem],
    *,
    horizon: int = 7,
    quantile_meta: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Menjumlahkan prediksi per minggu lebih dulu lalu membulatkan ke atas (ceil) standar V4 DS."""
    grouped: dict[str, list[MenuForecastItem]] = defaultdict(list)
    for item in menu_forecasts:
        grouped[item.item_name].append(item)

    q_meta_map = quantile_meta or {}
    summary: list[dict[str, Any]] = []
    for item_name, rows in grouped.items():
        weekly_mean_raw = float(sum(r.forecast for r in rows))
        weekly_forecast_ceil = int(np.ceil(weekly_mean_raw))
        q_info = q_meta_map.get(item_name, {})
        p80_uplift = float(q_info.get("p80_daily_uplift", 0.0))
        p90_uplift = float(q_info.get("p90_daily_uplift", 0.0))
        weekly_p80_raw = max(weekly_mean_raw, weekly_mean_raw + p80_uplift * len(rows))
        weekly_p90_raw = max(weekly_p80_raw, weekly_mean_raw + p90_uplift * len(rows))
        summary.append(
            {
                "item_name": item_name,
                "model_used": rows[0].model_used,
                "horizon_days": len(rows),
                "weekly_forecast_mean_raw": round(weekly_mean_raw, 2),
                "weekly_forecast_ceil": weekly_forecast_ceil,
                "weekly_p80_ceil": int(np.ceil(weekly_p80_raw)),
                "weekly_p90_ceil": int(np.ceil(weekly_p90_raw)),
            }
        )
    return summary


def _predict_from_csv_fallback(
    csv_path: Path,
    *,
    horizon: int,
    forecast_dates: list[date],
    menu_meta: dict[str, dict[str, str]],
) -> list[MenuForecastItem]:
    """Fallback membaca app/data/forecast_7_days.csv jika file joblib belum tersedia."""
    df = pd.read_csv(csv_path)
    items: list[MenuForecastItem] = []
    for item_name, meta in menu_meta.items():
        sub = df[df["item_name"] == item_name].sort_values("date").head(horizon)
        if sub.empty:
            continue
        for idx, (_, row) in enumerate(sub.iterrows()):
            if idx >= len(forecast_dates):
                break
            val = max(0.0, float(row.get("forecast", 0.0)))
            items.append(
                MenuForecastItem(
                    forecast_date=forecast_dates[idx],
                    menu_id=meta.get("menu_id") or None,
                    menu_code=meta.get("menu_code") or None,
                    item_name=item_name,
                    model_used=str(row.get("model_used", "SARIMA")),
                    forecast=round(val, 2),
                    forecast_rounded=int(row.get("forecast_rounded", round(val))),
                    forecast_safe_stock=int(row.get("forecast_safe_stock", np.ceil(val))),
                    ci_lower=round(max(0.0, float(row.get("ci_lower", 0.0))), 2),
                    ci_upper=round(max(0.0, float(row.get("ci_upper", val))), 2),
                    estimated_sales_rp=0.0,
                )
            )
    return items


def predict_sales(
    *,
    horizon: int = 7,
    start_date: Optional[date] = None,
    save_to_db: bool = True,
    models_path: Path = MODELS_PATH,
) -> PredictSalesResponse:
    """Menjalankan prediksi penjualan H+1 s/d H+7 dan menyimpannya ke Supabase."""
    run_date_str = today_wib_str()
    base_start = start_date or (now_wib().date() + timedelta(days=1))
    forecast_dates = [base_start + timedelta(days=i) for i in range(horizon)]
    menu_meta = _load_menu_metadata()
    quantile_meta = _load_v4_quantile_metadata()

    model_version = "SARIMAX-V4"
    try:
        bundle = load_sarimax_bundle(models_path)
        ensemble_bundle = load_ensemble_bundle()
        menu_forecasts = _predict_from_models(
            bundle,
            horizon=horizon,
            forecast_dates=forecast_dates,
            menu_meta=menu_meta,
            ensemble_bundle=ensemble_bundle,
            quantile_meta=quantile_meta,
        )
        if ensemble_bundle is not None and any(m.model_used == "Hybrid-Ensemble" for m in menu_forecasts):
            model_version = "Hybrid-Ensemble-V4"
    except Exception as exc:
        logger.warning("Gagal memuat model joblib (%s), mencoba fallback CSV.", exc)
        menu_forecasts = _predict_from_csv_fallback(
            FALLBACK_FORECAST_CSV,
            horizon=horizon,
            forecast_dates=forecast_dates,
            menu_meta=menu_meta,
        )
        model_version = "SARIMA-CSV-Fallback"

    daily_rp: dict[date, float] = defaultdict(float)
    daily_qty: dict[date, int] = defaultdict(int)
    for item in menu_forecasts:
        daily_rp[item.forecast_date] += item.estimated_sales_rp
        daily_qty[item.forecast_date] += item.forecast_rounded

    daily_totals = [
        ForecastDay(
            tanggal=d,
            prediksi_penjualan_rp=round(daily_rp[d], 2),
            prediksi_porsi=daily_qty[d],
        )
        for d in forecast_dates
    ]

    run_id: Optional[str] = None
    saved_to_db = False
    if save_to_db and menu_forecasts:
        run_id, saved_to_db = save_forecast_run_and_items(
            run_date=run_date_str,
            horizon_days=horizon,
            model_name=model_version,
            menu_forecasts=[m.model_dump() for m in menu_forecasts],
            notes=f"Prediksi {len(menu_meta)} menu aktif untuk {horizon} hari.",
        )

    return PredictSalesResponse(
        run_id=run_id,
        run_date=run_date_str,
        horizon=horizon,
        model_version=model_version,
        daily_totals=daily_totals,
        menu_forecasts=menu_forecasts,
        weekly_summary=build_weekly_summary(menu_forecasts, horizon=horizon, quantile_meta=quantile_meta),
        saved_to_db=saved_to_db,
    )


def to_sales_forecast_input(resp: PredictSalesResponse) -> SalesForecastInput:
    """Mengonversi PredictSalesResponse menjadi SalesForecastInput untuk Executive Summary."""
    return SalesForecastInput(
        forecast=resp.daily_totals,
        catatan=f"Model {resp.model_version}, horizon {resp.horizon} hari (run_date={resp.run_date}).",
    )


def extract_daily_portion_map(
    resp: PredictSalesResponse,
    *,
    target_date: Optional[date] = None,
    quantity_col: QuantityCol = "forecast_rounded",
) -> tuple[str, dict[str, float]]:
    """Mengambil peta {item_name: porsi} untuk satu tanggal target (default H+1)."""
    if not resp.menu_forecasts:
        raise ValueError("Hasil forecast kosong, tidak ada porsi menu yang dapat dihitung.")

    available_dates = sorted({m.forecast_date for m in resp.menu_forecasts})
    selected = target_date if target_date in available_dates else available_dates[0]

    portions: dict[str, float] = {}
    for item in resp.menu_forecasts:
        if item.forecast_date == selected:
            portions[item.item_name] = float(getattr(item, quantity_col))
    return str(selected), portions
