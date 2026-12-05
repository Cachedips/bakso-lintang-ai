"""Melatih dan menyimpan model SARIMA/SARIMAX per menu dari data historis & best_model_parameters.csv."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from app.forecast_service import EXOG_FEATURE_COLUMNS_V2, build_exog_matrix

DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "app" / "models"


def train_and_save_models(
    demand_csv: Path = DATA_DIR / "daily_item_demand.csv",
    params_csv: Path = DATA_DIR / "best_model_parameters.csv",
    menus_csv: Path = DATA_DIR / "seed" / "menus.csv",
    output_path: Path = MODELS_DIR / "sarimax_models.joblib",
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

    bundle: dict[str, dict[str, Any]] = {}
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
        bundle[item_name] = {
            "fitted_results": fitted,
            "order": order,
            "seasonal_order": seasonal_order,
            "preferred_model": "SARIMAX",
            "exog_columns": list(EXOG_FEATURE_COLUMNS_V2),
            "avg_unit_price": avg_unit_price,
            "last_history_date": series.index.max().strftime("%Y-%m-%d"),
            "history_start_date": series.index.min().strftime("%Y-%m-%d"),
        }
        print(f"Trained {item_name}: order={order}, seasonal={seasonal_order}, exog={EXOG_FEATURE_COLUMNS_V2}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    print(f"Saved {len(bundle)} models to {output_path}")
    return bundle


if __name__ == "__main__":
    train_and_save_models()
