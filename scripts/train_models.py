"""Melatih dan menyimpan model V4 (SARIMAX + Hybrid Ensemble untuk Smooth/Erratic, Croston SBA untuk Intermittent/Lumpy, 0 untuk menu mati)."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from app.forecast_service import (
    ENSEMBLE_FEATURE_COLUMNS,
    EXOG_FEATURE_COLUMNS_V2,
    INACTIVE_ZERO_DAYS_THRESHOLD,
    _load_v4_quantile_metadata,
    build_exog_matrix,
    build_ml_features_for_series,
    count_trailing_zeros,
    croston_sba_forecast,
    forecast_ml_recursive,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "app" / "models"


def _build_rf_model() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)


def _build_mlp_model() -> Any:
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    )


def train_and_save_models(
    demand_csv: Path = DATA_DIR / "daily_item_demand.csv",
    params_csv: Path = DATA_DIR / "best_model_parameters_v4.csv",
    menus_csv: Path = DATA_DIR / "seed" / "menus.csv",
    output_path: Path = MODELS_DIR / "sarimax_models.joblib",
    ensemble_output_path: Path = MODELS_DIR / "ai_ensemble_models.joblib",
) -> dict[str, dict[str, Any]]:
    if not params_csv.exists():
        params_csv = DATA_DIR / "best_model_parameters.csv"

    df_demand = pd.read_csv(demand_csv)
    df_demand["date"] = pd.to_datetime(df_demand["date"])
    df_params = pd.read_csv(params_csv)
    df_menus = pd.read_csv(menus_csv)
    v4_meta = _load_v4_quantile_metadata()

    active_menus = set(df_menus[df_menus["category"] != "produk_setengah_jadi"]["name"].astype(str))
    params_map = {
        str(row["item_name"]): row.to_dict()
        for _, row in df_params.iterrows()
        if str(row["item_name"]) in active_menus
    }

    sarimax_bundle: dict[str, dict[str, Any]] = {}
    ensemble_models: dict[str, dict[str, Any]] = {}
    rf_sq_errors: list[float] = []
    mlp_sq_errors: list[float] = []

    for item_name, p_row in params_map.items():
        sub = df_demand[df_demand["item_name"] == item_name].sort_values("date")
        if sub.empty:
            continue
        series = sub.set_index("date")["qty_net"].asfreq("D").fillna(0.0)
        total_qty = float(sub["qty_net"].sum()) if "qty_net" in sub.columns else 0.0
        total_sales = float(sub["net_sales"].sum()) if "net_sales" in sub.columns else 0.0
        avg_unit_price = round(total_sales / total_qty, 2) if total_qty > 0 else 0.0

        trailing_zeros = count_trailing_zeros(series)
        is_inactive = trailing_zeros >= INACTIVE_ZERO_DAYS_THRESHOLD or bool(
            v4_meta.get(item_name, {}).get("is_inactive", False)
        )
        op_model = str(p_row.get("operational_model", "")).strip()
        sbc_class = str(p_row.get("sbc_class", "")).strip()

        if is_inactive:
            sarimax_bundle[item_name] = {
                "model_type": "inactive",
                "is_inactive": True,
                "skip_ensemble": True,
                "preferred_model": "Inactive-Zero",
                "avg_unit_price": avg_unit_price,
                "last_history_date": series.index.max().strftime("%Y-%m-%d"),
                "history_start_date": series.index.min().strftime("%Y-%m-%d"),
            }
            print(f"Configured {item_name}: Inactive-Zero (trailing_zeros={trailing_zeros})")
            continue

        if op_model == "Croston SBA" or sbc_class in {"Intermittent", "Lumpy"}:
            daily_rate = float(croston_sba_forecast(series, horizon=1)[0])
            sarimax_bundle[item_name] = {
                "model_type": "croston_sba",
                "is_inactive": False,
                "skip_ensemble": True,
                "croston_daily_rate": daily_rate,
                "preferred_model": "Croston SBA",
                "avg_unit_price": avg_unit_price,
                "last_history_date": series.index.max().strftime("%Y-%m-%d"),
                "history_start_date": series.index.min().strftime("%Y-%m-%d"),
            }
            print(f"Configured {item_name}: Croston SBA V4 (daily_rate={daily_rate:.4f})")
            continue

        # Smooth / Erratic -> SARIMAX V4 + Hybrid Ensemble (RandomForest & MLP)
        exog = build_exog_matrix(series.index)
        order_raw = p_row.get("sarimax_order")
        seasonal_raw = p_row.get("sarimax_seasonal")
        if pd.isna(order_raw) or str(order_raw).strip() in {"", "N/A"}:
            order_raw = p_row["sarima_order"]
            seasonal_raw = p_row["sarima_seasonal"]
        order = ast.literal_eval(str(order_raw))
        seasonal_order = ast.literal_eval(str(seasonal_raw))
        trend = "c" if (order[1] == 0 and seasonal_order[1] == 0) else "n"

        model = SARIMAX(
            endog=series,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)
        sarimax_bundle[item_name] = {
            "model_type": "sarimax",
            "is_inactive": False,
            "skip_ensemble": False,
            "fitted_results": fitted,
            "order": order,
            "seasonal_order": seasonal_order,
            "preferred_model": "SARIMAX",
            "exog_columns": list(EXOG_FEATURE_COLUMNS_V2),
            "avg_unit_price": avg_unit_price,
            "last_history_date": series.index.max().strftime("%Y-%m-%d"),
            "history_start_date": series.index.min().strftime("%Y-%m-%d"),
        }

        if len(series) > 28:
            train_s, val_s = series.iloc[:-14], series.iloc[-14:]
            x_tr, y_tr = build_ml_features_for_series(train_s)
            val_dates = [ts.date() for ts in val_s.index]
            rf_val = _build_rf_model().fit(x_tr, y_tr)
            mlp_val = _build_mlp_model().fit(x_tr, y_tr)
            rf_pred = forecast_ml_recursive(rf_val, train_s.tail(14).tolist(), val_dates)
            mlp_pred = forecast_ml_recursive(mlp_val, train_s.tail(14).tolist(), val_dates)
            rf_sq_errors.extend(((val_s.to_numpy(dtype=float) - rf_pred) ** 2).tolist())
            mlp_sq_errors.extend(((val_s.to_numpy(dtype=float) - mlp_pred) ** 2).tolist())

        x_full, y_full = build_ml_features_for_series(series)
        rf_full = _build_rf_model().fit(x_full, y_full)
        mlp_full = _build_mlp_model().fit(x_full, y_full)

        ensemble_models[item_name] = {
            "random_forest": rf_full,
            "mlp": mlp_full,
            "feature_columns": list(ENSEMBLE_FEATURE_COLUMNS),
            "history_tail": [float(v) for v in series.tail(14).tolist()],
        }
        print(f"Trained {item_name}: SARIMAX V4{order}{seasonal_order} + RandomForest + MLP")

    rf_rmse = float(np.sqrt(np.mean(rf_sq_errors))) if rf_sq_errors else 0.0
    mlp_rmse = float(np.sqrt(np.mean(mlp_sq_errors))) if mlp_sq_errors else float("inf")
    best_ml_model = "random_forest" if rf_rmse <= mlp_rmse else "mlp"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sarimax_bundle, output_path, compress=3)
    print(f"Saved {len(sarimax_bundle)} V4 models to {output_path}")

    ensemble_payload = {
        "best_ml_model": best_ml_model,
        "sarimax_weight": 0.5,
        "ml_weight": 0.5,
        "feature_columns": list(ENSEMBLE_FEATURE_COLUMNS),
        "models": ensemble_models,
    }
    joblib.dump(ensemble_payload, ensemble_output_path, compress=3)
    size_mb = ensemble_output_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(ensemble_models)} Smooth/Erratic ML/DL ensemble models to {ensemble_output_path} "
        f"({size_mb:.2f} MB, best_ml_model={best_ml_model})"
    )
    return sarimax_bundle


if __name__ == "__main__":
    train_and_save_models()
