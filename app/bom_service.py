"""Layanan Bill of Materials (BOM Engine SSoT v3.0 - Aftita) dan integrasi Supabase."""
from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from app.config import now_wib
from app.database import get_latest_ingredient_stocks, save_purchase_list_and_items
from app.forecast_service import extract_daily_portion_map, predict_sales
from app.schemas import BOMCalculationResponse, BOMItemOutput, QuantityCol

logger = logging.getLogger(__name__)

SEED_DIR = Path(__file__).resolve().parent / "data" / "seed"


class BOMEngine:
    """Mesin kalkulasi Bill of Materials (BOM) dua tingkat berbasis SSoT v3.0."""

    ADONAN_MENU_CODE = "SF001"
    ADONAN_ING_CODE = "ING023"
    ADONAN_BATCH_GRAMS = 6214.0  # Total gramasi bahan padat/cair dalam 1 batch ADONAN-01
    MIN_DEMAND_FACTOR = 0.85
    MAX_DEMAND_FACTOR = 1.15

    def __init__(
        self,
        ingredients_df: pd.DataFrame,
        menus_df: pd.DataFrame,
        recipe_items_df: pd.DataFrame,
        id_referensi_df: Optional[pd.DataFrame] = None,
    ) -> None:
        self.ingredients_df = ingredients_df.copy()
        self.menus_df = menus_df.copy()
        self.recipe_items_df = recipe_items_df.copy()
        self.id_referensi_df = id_referensi_df.copy() if id_referensi_df is not None else None
        self._build_lookup_maps()

    @classmethod
    def from_csv_dir(cls, data_dir: Union[str, Path] = SEED_DIR) -> "BOMEngine":
        """Memuat dataset master BOM langsung dari direktori file CSV."""
        base = Path(data_dir)
        ingredients_df = pd.read_csv(base / "ingredients.csv")
        menus_df = pd.read_csv(base / "menus.csv")
        recipe_items_df = pd.read_csv(base / "recipe_items.csv")
        ref_path = base / "id_referensi.csv"
        id_referensi_df = pd.read_csv(ref_path) if ref_path.exists() else None
        return cls(ingredients_df, menus_df, recipe_items_df, id_referensi_df)

    def _build_lookup_maps(self) -> None:
        """Membangun kamus pemetaan UUID <-> kode sederhana (INGxxx / MNUxxx / FGxxx)."""
        self.ing_by_uuid: Dict[str, Dict[str, Any]] = {}
        for _, row in self.ingredients_df.iterrows():
            self.ing_by_uuid[str(row["id"])] = row.to_dict()

        self.menu_by_uuid: Dict[str, Dict[str, Any]] = {}
        self.menu_alias_to_uuid: Dict[str, str] = {}
        for _, row in self.menus_df.iterrows():
            m_uuid = str(row["id"])
            self.menu_by_uuid[m_uuid] = row.to_dict()
            self.menu_alias_to_uuid[m_uuid] = m_uuid
            if pd.notna(row.get("code")):
                self.menu_alias_to_uuid[str(row["code"]).strip()] = m_uuid
            if pd.notna(row.get("name")):
                self.menu_alias_to_uuid[str(row["name"]).strip().lower()] = m_uuid

        self.ing_alias_to_uuid: Dict[str, str] = {u: u for u in self.ing_by_uuid}
        self.uuid_to_ing_code: Dict[str, str] = {}
        self.uuid_to_menu_code: Dict[str, str] = {}

        if self.id_referensi_df is not None:
            for _, row in self.id_referensi_df.iterrows():
                jenis = str(row.get("jenis_data", "")).strip()
                u = str(row.get("uuid", "")).strip()
                simple_id = str(row.get("id_sederhana", "")).strip()
                prod_code = str(row.get("kode_produk", "")).strip() if pd.notna(row.get("kode_produk")) else ""
                nama = str(row.get("nama", "")).strip().lower()

                if jenis == "ingredients" and u in self.ing_by_uuid:
                    self.uuid_to_ing_code[u] = simple_id
                    if simple_id:
                        self.ing_alias_to_uuid[simple_id] = u
                    if nama:
                        self.ing_alias_to_uuid[nama] = u
                elif jenis == "menus" and u in self.menu_by_uuid:
                    self.uuid_to_menu_code[u] = simple_id
                    if simple_id:
                        self.menu_alias_to_uuid[simple_id] = u
                    if prod_code:
                        self.menu_alias_to_uuid[prod_code] = u
                    if nama:
                        self.menu_alias_to_uuid[nama] = u

        self.adonan_ing_uuid = self.ing_alias_to_uuid.get(self.ADONAN_ING_CODE)
        self.adonan_menu_uuid = self.menu_alias_to_uuid.get(self.ADONAN_MENU_CODE)

    def _resolve_menu_uuid(self, key: str) -> Optional[str]:
        k = str(key).strip()
        if k in self.menu_alias_to_uuid:
            return self.menu_alias_to_uuid[k]
        return self.menu_alias_to_uuid.get(k.lower())

    def _resolve_ing_uuid(self, key: str) -> Optional[str]:
        k = str(key).strip()
        if k in self.ing_alias_to_uuid:
            return self.ing_alias_to_uuid[k]
        return self.ing_alias_to_uuid.get(k.lower())

    @classmethod
    def clamp_demand_factor(cls, demand_factor: float, enforce_bounds: bool = True) -> float:
        """Membatasi demand_factor di rentang [0.85, 1.15] (kecuali zero-demand test)."""
        val = float(demand_factor)
        if val == 0.0:
            return 0.0
        if not enforce_bounds:
            return val
        return max(cls.MIN_DEMAND_FACTOR, min(cls.MAX_DEMAND_FACTOR, val))

    def calculate(
        self,
        prediksi_porsi: Dict[str, float],
        sisa_stok: Optional[Dict[str, Optional[float]]] = None,
        demand_factor: float = 1.0,
        waste_pct: float = 0.0,
        enforce_demand_bounds: bool = True,
    ) -> Dict[str, Any]:
        """Menghitung daftar belanja bersih berbasis ING001-ING022 sesuai rumus SSoT v3.0."""
        effective_df = self.clamp_demand_factor(demand_factor, enforce_bounds=enforce_demand_bounds)
        effective_waste = max(0.0, float(waste_pct))

        normalized_stock: Dict[str, float] = {}
        if sisa_stok:
            for raw_key, raw_val in sisa_stok.items():
                ing_u = self._resolve_ing_uuid(raw_key)
                if ing_u is None:
                    continue
                if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                    val = 0.0
                else:
                    val = max(0.0, float(raw_val))
                normalized_stock[ing_u] = val

        gross_by_ing_uuid: Dict[str, float] = {u: 0.0 for u in self.ing_by_uuid}
        unmapped_menus: List[str] = []

        for raw_menu_key, raw_qty in (prediksi_porsi or {}).items():
            menu_u = self._resolve_menu_uuid(raw_menu_key)
            if menu_u is None:
                unmapped_menus.append(str(raw_menu_key))
                continue

            menu_info = self.menu_by_uuid[menu_u]
            if not bool(menu_info.get("is_active", True)):
                continue

            qty_forecast = max(0.0, float(raw_qty or 0.0))
            if qty_forecast == 0.0 or effective_df == 0.0:
                continue

            adjusted_qty = qty_forecast * effective_df * (1.0 + effective_waste)
            menu_recipes = self.recipe_items_df[self.recipe_items_df["menu_id"] == menu_u]

            for _, r_row in menu_recipes.iterrows():
                ing_u = str(r_row["ingredient_id"])
                qty_per_portion = float(r_row["quantity_per_portion"])
                if ing_u in gross_by_ing_uuid:
                    gross_by_ing_uuid[ing_u] += adjusted_qty * qty_per_portion

        total_adonan_gram = 0.0
        batch_multiplier = 0.0
        if self.adonan_ing_uuid and self.adonan_menu_uuid:
            total_adonan_gram = gross_by_ing_uuid.get(self.adonan_ing_uuid, 0.0)
            if total_adonan_gram > 0.0:
                batch_multiplier = total_adonan_gram / self.ADONAN_BATCH_GRAMS
                adonan_recipes = self.recipe_items_df[
                    self.recipe_items_df["menu_id"] == self.adonan_menu_uuid
                ]
                for _, a_row in adonan_recipes.iterrows():
                    sub_ing_u = str(a_row["ingredient_id"])
                    qty_per_batch = float(a_row["quantity_per_portion"])
                    if sub_ing_u in gross_by_ing_uuid:
                        gross_by_ing_uuid[sub_ing_u] += batch_multiplier * qty_per_batch

        items_output: List[Dict[str, Any]] = []
        total_estimated_cost = 0.0
        items_to_buy_count = 0

        for _, ing_row in self.ingredients_df.iterrows():
            ing_u = str(ing_row["id"])
            if str(ing_row.get("category", "")).strip() == "produk_setengah_jadi":
                continue

            ing_code = self.uuid_to_ing_code.get(ing_u, ing_u)
            kebutuhan_kotor = round(gross_by_ing_uuid.get(ing_u, 0.0), 6)
            min_stock = float(ing_row["min_stock_gram"]) if pd.notna(ing_row.get("min_stock_gram")) else 0.0
            total_target = round(kebutuhan_kotor + min_stock, 6)
            sisa = round(normalized_stock.get(ing_u, 0.0), 6)
            kebutuhan_netto = round(max(0.0, total_target - sisa), 6)

            conv_factor = float(ing_row["conversion_factor"]) if pd.notna(ing_row.get("conversion_factor")) else 1.0
            if conv_factor <= 0:
                conv_factor = 1.0

            if kebutuhan_netto > 0.0:
                ratio = round(kebutuhan_netto / conv_factor, 9)
                jumlah_pembelian = int(math.ceil(ratio))
            else:
                jumlah_pembelian = 0

            total_diterima = round(jumlah_pembelian * conv_factor, 6)
            est_price_raw = ing_row.get("estimated_price")
            estimated_price = float(est_price_raw) if pd.notna(est_price_raw) else None
            estimasi_biaya = round(jumlah_pembelian * estimated_price, 2) if estimated_price is not None else 0.0

            if jumlah_pembelian > 0:
                items_to_buy_count += 1
            total_estimated_cost += estimasi_biaya

            items_output.append(
                {
                    "ingredient_code": ing_code,
                    "ingredient_id": ing_u,
                    "name": str(ing_row["name"]),
                    "base_unit": str(ing_row["base_unit"]),
                    "kebutuhan_kotor": round(kebutuhan_kotor, 4),
                    "min_stock_gram": round(min_stock, 4),
                    "total_target_stok": round(total_target, 4),
                    "sisa_stok": round(sisa, 4),
                    "kebutuhan_netto": round(kebutuhan_netto, 4),
                    "jumlah_pembelian": jumlah_pembelian,
                    "purchase_unit": str(ing_row["purchase_unit"]),
                    "conversion_factor": conv_factor,
                    "total_diterima": round(total_diterima, 4),
                    "estimated_price": estimated_price,
                    "estimasi_biaya": estimasi_biaya,
                }
            )

        return {
            "status": "draft",
            "ssot_version": "v3.0",
            "parameters": {
                "demand_factor_input": float(demand_factor),
                "demand_factor_applied": effective_df,
                "waste_pct": effective_waste,
                "stock_mode": "opsi_b" if sisa_stok else "opsi_a_fallback",
                "total_adonan_gram": round(total_adonan_gram, 4),
                "adonan_batch_multiplier": round(batch_multiplier, 6),
            },
            "summary": {
                "total_ingredients": len(items_output),
                "items_to_buy": items_to_buy_count,
                "total_estimasi_biaya": round(total_estimated_cost, 2),
                "unmapped_menus": unmapped_menus,
            },
            "items": items_output,
        }


@lru_cache
def get_bom_engine() -> BOMEngine:
    return BOMEngine.from_csv_dir(SEED_DIR)


def calculate_bom(
    *,
    prediksi_porsi: Optional[Dict[str, float]] = None,
    sisa_stok: Optional[Dict[str, Optional[float]]] = None,
    target_date: Optional[date] = None,
    quantity_col: QuantityCol = "forecast_rounded",
    demand_factor: float = 1.0,
    waste_pct: float = 0.0,
    save_to_db: bool = True,
) -> BOMCalculationResponse:
    """Menghitung kebutuhan bahan baku (BOM) dan menyimpannya ke purchase_lists & purchase_list_items."""
    resolved_date = str(target_date or (now_wib().date() + timedelta(days=1)))
    portions = prediksi_porsi

    if portions is None:
        fc_resp = predict_sales(horizon=7, start_date=target_date, save_to_db=False)
        resolved_date, portions = extract_daily_portion_map(
            fc_resp,
            target_date=target_date,
            quantity_col=quantity_col,
        )

    stock_map = sisa_stok if sisa_stok is not None else get_latest_ingredient_stocks()

    engine = get_bom_engine()
    raw_result = engine.calculate(
        prediksi_porsi=portions,
        sisa_stok=stock_map,
        demand_factor=demand_factor,
        waste_pct=waste_pct,
    )

    purchase_list_id: Optional[str] = None
    saved_to_db = False
    if save_to_db:
        purchase_list_id, saved_to_db = save_purchase_list_and_items(
            target_date=resolved_date,
            bom_result=raw_result,
        )

    return BOMCalculationResponse(
        purchase_list_id=purchase_list_id,
        target_date=resolved_date,
        status=raw_result["status"],
        ssot_version=raw_result["ssot_version"],
        parameters=raw_result["parameters"],
        summary=raw_result["summary"],
        items=[BOMItemOutput.model_validate(item) for item in raw_result["items"]],
        saved_to_db=saved_to_db,
    )
