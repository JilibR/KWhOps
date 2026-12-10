from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from tariff_agent import pricing_tool
from tariff_agent.pricing_tool import TariffOffer


def _make_prepared_df() -> pd.DataFrame:
    """Build a prepared V-test DataFrame matching build_offers's normalized schema."""
    part_names = [*pricing_tool.PARTS, pricing_tool.FIXED_FEE_PART]
    var_part = part_names[0]
    fixed_part = pricing_tool.FIXED_FEE_PART

    rows = [
        # Eneco: 90 EUR + 3500 * 0.14 = 580.0 EUR
        {
            "energy_type": "elektriciteit",
            "provider": "Eneco",
            "offer_name": "Zon & Wind",
            "price_part": var_part,
            "price": 14.0,
        },
        {
            "energy_type": "elektriciteit",
            "provider": "Eneco",
            "offer_name": "Zon & Wind",
            "price_part": fixed_part,
            "price": 90.0,
        },
        # Luminus: 180 EUR + 3500 * 0.11 = 565.0 EUR
        {
            "energy_type": "elektriciteit",
            "provider": "Luminus",
            "offer_name": "Optifix",
            "price_part": var_part,
            "price": 11.0,
        },
        {
            "energy_type": "elektriciteit",
            "provider": "Luminus",
            "offer_name": "Optifix",
            "price_part": fixed_part,
            "price": 180.0,
        },
        # Fixed fee == 0 -> excluded by precompute_all_tiers (annual_fixed_fee_eur > 0)
        {
            "energy_type": "elektriciteit",
            "provider": "ZeroFeeCo",
            "offer_name": "ZeroOffer",
            "price_part": var_part,
            "price": 15.0,
        },
        {
            "energy_type": "elektriciteit",
            "provider": "ZeroFeeCo",
            "offer_name": "ZeroOffer",
            "price_part": fixed_part,
            "price": 0.0,
        },
        # Gas offer -> excluded from electricity offers
        {
            "energy_type": "aardgas",
            "provider": "GasSupplier",
            "offer_name": "Aardgas Vast",
            "price_part": var_part,
            "price": 5.0,
        },
        {
            "energy_type": "aardgas",
            "provider": "GasSupplier",
            "offer_name": "Aardgas Vast",
            "price_part": fixed_part,
            "price": 85.0,
        },
    ]
    return pd.DataFrame(rows)


def test_build_offers_and_precompute_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / "tariffs_precomputed.json"
    prepared_df = _make_prepared_df()
    built_offers = pricing_tool.build_offers(prepared_df, fixed_fee_eur=0.0)

    monkeypatch.setattr(
        pricing_tool,
        "get_settings",
        lambda: SimpleNamespace(vtest_csv_path="dummy.csv", annual_fixed_fee_eur=0.0),
    )
    monkeypatch.setattr(
        pricing_tool,
        "load_offers_from_csv",
        lambda *args, **kwargs: built_offers,
    )

    pricing_tool.precompute_all_tiers(cache_path=cache_path)

    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert "electricity" in payload

    offers_3500 = pricing_tool.lookup_precomputed_cost(
        annual_kwh=3500.0,
        energy_type="electricity",
        cache_path=cache_path,
    )

    providers = {item["provider"] for item in offers_3500}
    assert providers == {"Eneco", "Luminus"}
    assert "ZeroFeeCo" not in providers
    assert "GasSupplier" not in providers

    by_provider = {item["provider"]: item for item in offers_3500}
    assert by_provider["Luminus"]["estimated_annual_cost_eur"] == pytest.approx(565.0, abs=0.05)
    assert by_provider["Eneco"]["estimated_annual_cost_eur"] == pytest.approx(580.0, abs=0.05)
    assert by_provider["Luminus"]["estimated_monthly_cost_eur"] == pytest.approx(
        565.0 / 12.0, abs=0.05
    )


def test_tariff_offer_rejects_negative_fixed_fee() -> None:
    with pytest.raises(ValidationError):
        TariffOffer(
            provider="NegFeeCo",
            offer_name="NegOffer",
            energy_type="electricity",
            price_per_kwh_eur=0.14,
            annual_fixed_fee_eur=-25.0,
        )


def test_lookup_raises_when_cache_missing(tmp_path: Path) -> None:
    missing_cache = tmp_path / "missing_cache.json"

    with pytest.raises(FileNotFoundError):
        pricing_tool.lookup_precomputed_cost(
            annual_kwh=3500.0,
            energy_type="electricity",
            cache_path=missing_cache,
        )