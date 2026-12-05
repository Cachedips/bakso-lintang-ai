"""Melatih dan menyimpan model SARIMAX + Hybrid Ensemble (RandomForest & MLP) per menu."""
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
    build_exog_matrix,
    build_ml_features_for_series,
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
    params_csv: Path = DATA_DIR / "best_model_parameters.csv",
    menus_csv: Path = DATA_DIR / "seed" / "menus.csv",
    output_path: Path = MODELS_DIR / "sarimax_models.joblib",
    ensemble_output_path: Path = MODELS_DIR / "ai_ensemble_models.joblib",
) -> dict[str, dict[str, Any]]:
    df_demand = pd.read_csv(demand_csv)
    df_demand["date"] = pd.to_datetime(df_demand["date"])
    df_params = pd.read_csv(params_csv)
    df_menus = pd.read_csv(menus_csv)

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
        exog = build_exog_matrix(series.index)
        total_qty = float(sub["qty_net"].sum()) if "qty_net" in sub.columns else 0.0
        total_sales = float(sub["net_sales"].sum()) if "net_sales" in sub.columns else 0.0
        avg_unit_price = round(total_sales / total_qty, 2) if total_qty > 0 else 0.0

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
            "fitted_results": fitted,
            "order": order,
            "seasonal_order": seasonal_order,
            "preferred_model": "SARIMAX",
            "exog_columns": list(EXOG_FEATURE_COLUMNS_V2),
            "avg_unit_price": avg_unit_price,
            "last_history_date": series.index.max().strftime("%Y-%m-%d"),
            "history_start_date": series.index.min().strftime("%Y-%m-%d"),
        }

        # Validasi singkat 14 hari terakhir untuk memilih model ML/DL terbaik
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

        # Latih ulang model ML & DL pada seluruh data historis
        x_full, y_full = build_ml_features_for_series(series)
        rf_full = _build_rf_model().fit(x_full, y_full)
        mlp_full = _build_mlp_model().fit(x_full, y_full)

        ensemble_models[item_name] = {
            "random_forest": rf_full,
            "mlp": mlp_full,
            "feature_columns": list(ENSEMBLE_FEATURE_COLUMNS),
            "history_tail": [float(v) for v in series.tail(14).tolist()],
        }
        print(f"Trained {item_name}: SARIMAX{order}{seasonal_order} + RandomForest + MLP")

    rf_rmse = float(np.sqrt(np.mean(rf_sq_errors))) if rf_sq_errors else 0.0
    mlp_rmse = float(np.sqrt(np.mean(mlp_sq_errors))) if mlp_sq_errors else float("inf")
    best_ml_model = "random_forest" if rf_rmse <= mlp_rmse else "mlp"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sarimax_bundle, output_path, compress=3)
    print(f"Saved {len(sarimax_bundle)} SARIMAX models to {output_path}")

    ensemble_payload = {
        "best_ml_model": best_ml_model,
        "sarimax_weight": 0.7,
        "ml_weight": 0.3,
        "feature_columns": list(ENSEMBLE_FEATURE_COLUMNS),
        "models": ensemble_models,
    }
    joblib.dump(ensemble_payload, ensemble_output_path, compress=3)
    size_mb = ensemble_output_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(ensemble_models)} ML/DL ensemble models to {ensemble_output_path} "
        f"({size_mb:.2f} MB, best_ml_model={best_ml_model})"
    )
    return sarimax_bundle


if __name__ == "__main__":
    train_and_save_models()
