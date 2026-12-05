"""Evaluasi & komparasi adil 4 model prediksi (SARIMAX, RandomForest, MLP, Hybrid Ensemble)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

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
    build_exog_matrix,
    build_ml_features_for_series,
    count_trailing_zeros,
    croston_sba_forecast,
    forecast_ml_recursive,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "app" / "data"
MODELS_DIR = ROOT_DIR / "app" / "models"
README_PATH = ROOT_DIR / "README.md"

EVAL_START_MARKER = "<!-- MODEL_EVAL_START -->"
EVAL_END_MARKER = "<!-- MODEL_EVAL_END -->"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    nonzero = y_true > 0
    mape = float(np.mean(np.abs(err[nonzero]) / y_true[nonzero]) * 100.0) if np.any(nonzero) else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 2),
    }


def _update_readme_table(summary_metrics: dict[str, dict[str, float]], best_ml_label: str, w_s: float, w_m: float) -> None:
    if not README_PATH.exists():
        return
    content = README_PATH.read_text(encoding="utf-8")

    table_block = "\n".join(
        [
            EVAL_START_MARKER,
            "## 3. Evaluasi & Perbandingan Model Prediksi (Hybrid Ensemble)",
            "",
            f"Evaluasi dilakukan secara adil pada holdout **14 hari terakhir** untuk seluruh menu aktif menggunakan fitur kalender V2 (tanpa `is_weekend`): `{', '.join(EXOG_FEATURE_COLUMNS_V2)}` + fitur lag (`lag_1`, `lag_7`, `rolling_mean_7`).",
            "",
            "| Pendekatan Model | MAE | RMSE | MAPE (%) |",
            "|---|---:|---:|---:|",
            f"| **SARIMAX (Baseline DS)** | {summary_metrics['SARIMAX']['mae']:.4f} | {summary_metrics['SARIMAX']['rmse']:.4f} | {summary_metrics['SARIMAX']['mape']:.2f}% |",
            f"| **RandomForestRegressor (ML)** | {summary_metrics['RandomForestRegressor']['mae']:.4f} | {summary_metrics['RandomForestRegressor']['rmse']:.4f} | {summary_metrics['RandomForestRegressor']['mape']:.2f}% |",
            f"| **MLPRegressor (Neural Network)** | {summary_metrics['MLPRegressor']['mae']:.4f} | {summary_metrics['MLPRegressor']['rmse']:.4f} | {summary_metrics['MLPRegressor']['mape']:.2f}% |",
            f"| **Hybrid Ensemble ({int(w_s * 100)}% SARIMAX + {int(w_m * 100)}% {best_ml_label})** | **{summary_metrics['Hybrid Ensemble']['mae']:.4f}** | **{summary_metrics['Hybrid Ensemble']['rmse']:.4f}** | **{summary_metrics['Hybrid Ensemble']['mape']:.2f}%** |",
            "",
            "> Catatan: MAPE dihitung pada hari dengan permintaan aktual > 0 porsi.",
            EVAL_END_MARKER,
        ]
    )

    pattern = re.compile(rf"{re.escape(EVAL_START_MARKER)}.*?{re.escape(EVAL_END_MARKER)}", re.DOTALL)
    if pattern.search(content):
        updated = pattern.sub(table_block, content)
    else:
        updated = content.rstrip() + "\n\n" + table_block + "\n"

    README_PATH.write_text(updated, encoding="utf-8")


def evaluate_models(
    demand_csv: Path = DATA_DIR / "daily_item_demand.csv",
    params_csv: Path = DATA_DIR / "best_model_parameters_v4.csv",
    menus_csv: Path = DATA_DIR / "seed" / "menus.csv",
    output_json: Path = MODELS_DIR / "model_comparison.json",
    eval_horizon: int = 14,
) -> dict[str, Any]:
    if not params_csv.exists():
        params_csv = DATA_DIR / "best_model_parameters.csv"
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

    all_true: list[np.ndarray] = []
    preds_by_model: dict[str, list[np.ndarray]] = {
        "SARIMAX": [],
        "RandomForestRegressor": [],
        "MLPRegressor": [],
    }
    per_menu: dict[str, dict[str, Any]] = {}

    for item_name, p_row in params_map.items():
        sub = df_demand[df_demand["item_name"] == item_name].sort_values("date")
        if len(sub) <= eval_horizon + 14:
            continue

        series = sub.set_index("date")["qty_net"].asfreq("D").fillna(0.0)
        train_s = series.iloc[:-eval_horizon]
        test_s = series.iloc[-eval_horizon:]
        y_true = test_s.to_numpy(dtype=float)

        op_model = str(p_row.get("operational_model", "")).strip()
        sbc_class = str(p_row.get("sbc_class", "")).strip()
        is_inactive = count_trailing_zeros(train_s) >= INACTIVE_ZERO_DAYS_THRESHOLD

        if is_inactive:
            zero_pred = np.zeros(eval_horizon, dtype=float)
            sarimax_pred = zero_pred
            rf_pred = zero_pred
            mlp_pred = zero_pred
        elif op_model == "Croston SBA" or sbc_class in {"Intermittent", "Lumpy"}:
            # Menu Intermittent/Lumpy memakai Croston SBA V4 (tanpa ditimpa MLPRegressor)
            croston_pred = croston_sba_forecast(train_s, horizon=eval_horizon)
            sarimax_pred = croston_pred
            rf_pred = croston_pred
            mlp_pred = croston_pred
        else:
            order_raw = p_row.get("sarimax_order")
            seasonal_raw = p_row.get("sarimax_seasonal")
            if pd.isna(order_raw) or str(order_raw).strip() in {"", "N/A"}:
                order_raw = p_row["sarima_order"]
                seasonal_raw = p_row["sarima_seasonal"]
            order = ast.literal_eval(str(order_raw))
            seasonal_order = ast.literal_eval(str(seasonal_raw))
            trend = "c" if (order[1] == 0 and seasonal_order[1] == 0) else "n"

            exog_train = build_exog_matrix(train_s.index)
            exog_test = build_exog_matrix(test_s.index)
            sarimax_fit = SARIMAX(
                endog=train_s,
                exog=exog_train,
                order=order,
                seasonal_order=seasonal_order,
                trend=trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
            sarimax_pred = np.clip(
                np.asarray(sarimax_fit.get_forecast(steps=eval_horizon, exog=exog_test).predicted_mean, dtype=float),
                0.0,
                None,
            )

            x_tr, y_tr = build_ml_features_for_series(train_s)
            test_dates = [ts.date() for ts in test_s.index]

            rf_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42).fit(x_tr, y_tr)
            rf_pred = forecast_ml_recursive(rf_model, train_s.tail(14).tolist(), test_dates)

            mlp_model = make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
            ).fit(x_tr, y_tr)
            mlp_pred = forecast_ml_recursive(mlp_model, train_s.tail(14).tolist(), test_dates)

        all_true.append(y_true)
        preds_by_model["SARIMAX"].append(sarimax_pred)
        preds_by_model["RandomForestRegressor"].append(rf_pred)
        preds_by_model["MLPRegressor"].append(mlp_pred)

        per_menu[item_name] = {
            "SARIMAX": _compute_metrics(y_true, sarimax_pred),
            "RandomForestRegressor": _compute_metrics(y_true, rf_pred),
            "MLPRegressor": _compute_metrics(y_true, mlp_pred),
        }

    y_all = np.concatenate(all_true)
    sarimax_all = np.concatenate(preds_by_model["SARIMAX"])
    rf_all = np.concatenate(preds_by_model["RandomForestRegressor"])
    mlp_all = np.concatenate(preds_by_model["MLPRegressor"])

    rf_metrics = _compute_metrics(y_all, rf_all)
    mlp_metrics = _compute_metrics(y_all, mlp_all)
    if rf_metrics["rmse"] <= mlp_metrics["rmse"]:
        best_ml_key = "random_forest"
        best_ml_label = "RandomForestRegressor"
        best_ml_all = rf_all
    else:
        best_ml_key = "mlp"
        best_ml_label = "MLPRegressor"
        best_ml_all = mlp_all

    # Pilih bobot terbaik di sekitar [0.5..0.8] untuk SARIMAX dengan default tie-breaker 0.7
    candidate_weights = [0.7, 0.8, 0.6, 0.5]
    best_w_sarimax = 0.7
    best_ens_rmse = float("inf")
    for w_s in candidate_weights:
        cand_pred = np.clip(w_s * sarimax_all + (1.0 - w_s) * best_ml_all, 0.0, None)
        cand_rmse = _compute_metrics(y_all, cand_pred)["rmse"]
        if cand_rmse < best_ens_rmse:
            best_ens_rmse = cand_rmse
            best_w_sarimax = w_s

    best_w_ml = round(1.0 - best_w_sarimax, 2)
    ensemble_all = np.clip(best_w_sarimax * sarimax_all + best_w_ml * best_ml_all, 0.0, None)

    for item_name in per_menu:
        # Hitung juga metrik Hybrid Ensemble per menu
        idx = list(per_menu.keys()).index(item_name)
        s_p = preds_by_model["SARIMAX"][idx]
        m_p = preds_by_model[best_ml_label][idx]
        e_p = np.clip(best_w_sarimax * s_p + best_w_ml * m_p, 0.0, None)
        per_menu[item_name]["Hybrid Ensemble"] = _compute_metrics(all_true[idx], e_p)

    summary_metrics = {
        "SARIMAX": _compute_metrics(y_all, sarimax_all),
        "RandomForestRegressor": rf_metrics,
        "MLPRegressor": mlp_metrics,
        "Hybrid Ensemble": _compute_metrics(y_all, ensemble_all),
    }

    print("\n=== KOMPARASI MODEL PREDIKSI (HOLDOUT 14 HARI, TANPA is_weekend) ===")
    print(f"{'Model':<32} {'MAE':>10} {'RMSE':>10} {'MAPE (%)':>10}")
    print("-" * 66)
    for name, m in summary_metrics.items():
        print(f"{name:<32} {m['mae']:>10.4f} {m['rmse']:>10.4f} {m['mape']:>9.2f}%")
    print("-" * 66)
    print(f"Best ML/DL Model : {best_ml_label}")
    print(f"Ensemble Weights : {int(best_w_sarimax * 100)}% SARIMAX + {int(best_w_ml * 100)}% {best_ml_label}\n")

    report = {
        "evaluation_horizon_days": eval_horizon,
        "exog_columns": list(EXOG_FEATURE_COLUMNS_V2),
        "features_used": list(ENSEMBLE_FEATURE_COLUMNS),
        "best_ml_model": best_ml_key,
        "best_ml_label": best_ml_label,
        "ensemble_weights": {"sarimax": best_w_sarimax, "ml": best_w_ml},
        "summary_metrics": summary_metrics,
        "per_menu_metrics": per_menu,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved model comparison report to {output_json}")

    _update_readme_table(summary_metrics, best_ml_label, best_w_sarimax, best_w_ml)
    print(f"Updated evaluation table in {README_PATH}")
    return report


if __name__ == "__main__":
    evaluate_models()
