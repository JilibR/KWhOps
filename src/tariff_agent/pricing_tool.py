from __future__ import annotations

import json
import re
from pathlib import Path

import mlflow
import pandas as pd
from pydantic import BaseModel, Field

from tariff_agent.config import get_settings
from utils.clean_csv import load_clean_vtest_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "tariffs_precomputed.json"
DEFAULT_KWH_TIERS: list[float] = [2000.0, 3500.0, 5000.0, 7500.0, 10000.0]


class TariffOffer(BaseModel):
    """Normalized energy offer validated with Pydantic."""

    provider: str
    offer_name: str
    energy_type: str = Field(pattern="^(electricity|gas)$")
    price_per_kwh_eur: float = Field(gt=0)
    annual_fixed_fee_eur: float = Field(ge=0)


class CostEstimate(BaseModel):
    """Deterministic cost result returned by the pricing tool."""

    provider: str
    offer_name: str
    annual_kwh: float
    estimated_annual_cost_eur: float
    estimated_monthly_cost_eur: float


RENAME_MAP: dict[str, str] = {
    "Energietype": "energy_type",
    "Handelsnaam": "provider",
    "Productnaam": "offer_name",
    "Prijsonderdeel": "price_part",
    "Prijs": "price",
}

# Variable components in c€/kWh
PARTS: list[str] = [
    "Enkelvoudige meter dagtarief (c€/kWh)",
    "Kosten groene stroom (c€/kWh)",
    "Kosten WKK (c€/kWh)",
]

# Fixed annual fee component in €/year
FIXED_FEE_PART = "Vaste vergoeding (€)"


def _to_float(val: object) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    cleaned = str(val).replace("\xa0", " ").strip()
    cleaned = re.sub(r"[€$]", "", cleaned).replace(",", ".").strip()
    if not cleaned or cleaned in {"-", "n.v.t.", "n/a"}:
        return None
    return float(cleaned)


def _select_latest_month_rows(df: pd.DataFrame, month_col: str = "Maand") -> pd.DataFrame:
    """Find the last non-empty value of `month_col` and keep all rows with that value."""
    if month_col not in df.columns or df.empty:
        return df

    df_cleaned = df[month_col].astype(str).str.strip()
    df_non_empty = df_cleaned[
        df_cleaned.ne("") & df_cleaned.str.lower().ne("nan") & df_cleaned.str.lower().ne("none")
    ]
    if df_non_empty.empty:
        return df

    latest_value = df_non_empty.iloc[-1]
    return df[df[month_col] == latest_value]


def _prepare_latest_month_df(
    df: pd.DataFrame,
    month_col: str = "Maand",
) -> pd.DataFrame:
    """Filter rows for the latest month in `month_col`, rename columns with RENAME_MAP, and parse prices."""
    latest_df = _select_latest_month_rows(df, month_col=month_col)
    renamed = latest_df[list(RENAME_MAP.keys())].rename(columns=RENAME_MAP)
    renamed["price"] = renamed["price"].map(_to_float)
    return renamed


def build_offers(
    df: pd.DataFrame,
    fixed_fee_eur: float = 0.0,
    month_col: str = "Maand",
) -> list[TariffOffer]:
    """Build validated TariffOffer objects from prepared or raw V-test DataFrame rows."""
    if all(col in df.columns for col in RENAME_MAP):
        df_prepared = _prepare_latest_month_df(df, month_col=month_col)
    else:
        df_prepared = df.copy()
        if "price" in df_prepared.columns:
            df_prepared["price"] = df_prepared["price"].map(_to_float)

    target_parts = [*PARTS, FIXED_FEE_PART]
    df_filtered = df_prepared[df_prepared["price_part"].isin(target_parts)]

    offers: list[TariffOffer] = []
    for (energy, provider, product), grp in df_filtered.groupby(
        ["energy_type", "provider", "offer_name"], dropna=False
    ):
        parts_summary = grp.groupby("price_part", as_index=False)["price"].mean()
        part_values = dict(zip(parts_summary["price_part"], parts_summary["price"]))

        normalized_energy = (
            "gas" if str(energy).strip().lower() in {"aardgas", "gas"} else "electricity"
        )

        # Sum variable parts (c€/kWh) and convert to €/kWh
        kwh_cents = sum(
            float(part_values[p]) for p in PARTS if p in part_values and pd.notna(part_values[p])
        )
        price_eur_kwh = round(kwh_cents / 100.0, 6)
        if price_eur_kwh <= 0:
            continue

        # Extract "Vaste vergoeding (€)" if present, otherwise fallback to fixed_fee_eur
        raw_fixed = part_values.get(FIXED_FEE_PART)
        offer_fixed_fee = (
            round(float(raw_fixed), 2)
            if raw_fixed is not None and pd.notna(raw_fixed)
            else fixed_fee_eur
        )

        offers.append(
            TariffOffer(
                provider=str(provider).strip(),
                offer_name=str(product).strip(),
                energy_type=normalized_energy,
                price_per_kwh_eur=price_eur_kwh,
                annual_fixed_fee_eur=offer_fixed_fee,
            )
        )

    return offers


def load_offers_from_csv(
    csv_path: str | Path,
    fixed_fee_eur: float = 0.0,
    sep: str = ";",
    month_col: str = "Maand",
) -> list[TariffOffer]:
    """Load a V-test CSV file via the cleaner and build validated TariffOffer items."""
    df = load_clean_vtest_csv(csv_path, sep=sep)
    return build_offers(df, fixed_fee_eur=fixed_fee_eur, month_col=month_col)


@mlflow.trace(name="calculate_annual_cost", span_type="TOOL")
def calculate_annual_cost(
    annual_kwh: float,
    energy_type: str = "electricity",
    offers: list[TariffOffer] | None = None,
) -> list[CostEstimate]:
    """Compute annual and monthly energy costs deterministically, sorted cheapest first."""
    if annual_kwh <= 0:
        raise ValueError("annual_kwh must be greater than 0")
    if not offers:
        return []

    normalized_type = "gas" if energy_type.strip().lower() in {"aardgas", "gas"} else "electricity"

    estimates: list[CostEstimate] = []
    for offer in offers:
        if offer.energy_type != normalized_type:
            continue

        annual_cost = round(annual_kwh * offer.price_per_kwh_eur + offer.annual_fixed_fee_eur, 2)
        estimates.append(
            CostEstimate(
                provider=offer.provider,
                offer_name=offer.offer_name,
                annual_kwh=annual_kwh,
                estimated_annual_cost_eur=annual_cost,
                estimated_monthly_cost_eur=round(annual_cost / 12, 2),
            )
        )

    return sorted(estimates, key=lambda item: item.estimated_annual_cost_eur)


def precompute_all_tiers(
    kwh_tiers: list[float] | None = None,
    energy_types: list[str] | None = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> dict[str, dict[str, list[dict]]]:
    """Precompute electricity cost estimates across 5 kWh tiers and write them to JSON."""
    cfg = get_settings()
    csv_path = getattr(cfg, "vtest_csv_path", None) or getattr(cfg, "VTEST_CSV_PATH", "data/vtest.csv")
    fixed_fee = float(
        getattr(cfg, "annual_fixed_fee_eur", None)
        or getattr(cfg, "ANNUAL_FIXED_FEE_EUR", 0.0)
    )

    offers = [
        offer
        for offer in load_offers_from_csv(csv_path, fixed_fee_eur=fixed_fee, sep=";")
        if offer.energy_type == "electricity" and offer.annual_fixed_fee_eur > 0
    ]

    tiers = kwh_tiers or DEFAULT_KWH_TIERS
    cache_payload: dict[str, dict[str, list[dict]]] = {
        "electricity": {
            str(int(kwh)): [
                est.model_dump()
                for est in calculate_annual_cost(
                    annual_kwh=kwh,
                    energy_type="electricity",
                    offers=offers,
                )
            ]
            for kwh in tiers
        }
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(cache_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return cache_payload


@mlflow.trace(name="lookup_precomputed_cost", span_type="TOOL")
def lookup_precomputed_cost(
    annual_kwh: float,
    energy_type: str = "electricity",
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> list[dict]:
    """Read precomputed estimates from JSON for the closest kWh tier without recomputing."""
    if annual_kwh <= 0:
        raise ValueError("annual_kwh must be greater than 0")
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Precomputed cache not found at {cache_path}. Run precompute_all_tiers() first."
        )

    raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    normalized_type = "gas" if energy_type.strip().lower() in {"aardgas", "gas"} else "electricity"
    by_type = raw_cache.get(normalized_type) or {}
    if not by_type:
        return []

    closest_tier = min(by_type.keys(), key=lambda k: abs(float(k) - annual_kwh))
    return [CostEstimate(**item).model_dump() for item in by_type[closest_tier]]


if __name__ == "__main__":
    precompute_all_tiers()
    print(f"Precomputed cache written to {DEFAULT_CACHE_PATH}")