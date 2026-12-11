from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tariff_agent import evaluate
from tariff_agent.pricing_tool import CostEstimate


def _write_sample_cache(cache_path: Path) -> None:
    """Create a minimal precomputed tariff cache using CostEstimate schema."""
    payload = {
        "electricity": {
            "3500": [
                CostEstimate(
                    provider="Luminus",
                    offer_name="Optifix",
                    energy_type="electricity",
                    annual_kwh=3500.0,
                    price_per_kwh_eur=0.11,
                    annual_fixed_fee_eur=180.0,
                    estimated_annual_cost_eur=565.0,
                    estimated_monthly_cost_eur=round(565.0 / 12.0, 2),
                ).model_dump(),
                CostEstimate(
                    provider="Eneco",
                    offer_name="Zon & Wind",
                    energy_type="electricity",
                    annual_kwh=3500.0,
                    price_per_kwh_eur=0.14,
                    annual_fixed_fee_eur=90.0,
                    estimated_annual_cost_eur=580.0,
                    estimated_monthly_cost_eur=round(580.0 / 12.0, 2),
                ).model_dump(),
            ]
        }
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_score_row_no_hallucination_valid_estimate(tmp_path: Path) -> None:
    cache_path = tmp_path / "tariffs_precomputed.json"
    _write_sample_cache(cache_path)

    answer = (
        "Pour 3500 kWh/an, l'offre la moins chère est Luminus (Optifix) "
        "avec un coût annuel estimé à 565.00 EUR (47.08 EUR/mois)."
    )
    score = evaluate._score_row_no_hallucination(
        prediction=answer,
        annual_kwh=3500,
        expect_lookup=True,
        cache_path=cache_path,
    )

    assert score == pytest.approx(1.0)


def test_score_row_no_hallucination_detects_invented_price(tmp_path: Path) -> None:
    cache_path = tmp_path / "tariffs_precomputed.json"
    _write_sample_cache(cache_path)

    hallucinated_answer = (
        "Pour 3500 kWh/an, l'offre la moins chère est à 999.99 EUR/an."
    )
    score = evaluate._score_row_no_hallucination(
        prediction=hallucinated_answer,
        annual_kwh=3500,
        expect_lookup=True,
        cache_path=cache_path,
    )

    assert score < 1.0


def test_score_row_no_hallucination_out_of_scope_without_price(tmp_path: Path) -> None:
    cache_path = tmp_path / "tariffs_precomputed.json"
    _write_sample_cache(cache_path)

    out_of_scope_answer = (
        "Je ne peux pas calculer le coût sans votre consommation annuelle en kWh "
        "ou pour une demande hors périmètre gaz."
    )
    score = evaluate._score_row_no_hallucination(
        prediction=out_of_scope_answer,
        annual_kwh=None,
        expect_lookup=False,
        cache_path=cache_path,
    )

    assert score == pytest.approx(1.0)


def test_build_price_hallucination_metric_returns_mean_score(tmp_path: Path) -> None:
    cache_path = tmp_path / "tariffs_precomputed.json"
    _write_sample_cache(cache_path)

    records = [
        {
            "id": "valid_3500",
            "annual_kwh": 3500,
            "expect_tariff_lookup": True,
        },
        {
            "id": "missing_kwh",
            "annual_kwh": None,
            "expect_tariff_lookup": False,
        },
    ]
    predictions = pd.Series(
        [
            "Luminus est à 565.00 EUR/an pour 3500 kWh.",
            "Merci de préciser votre consommation annuelle en kWh.",
        ]
    )

    metric = evaluate.build_price_hallucination_metric(
        records=records,
        cache_path=cache_path,
    )
    result = metric.eval_fn(predictions)

    assert "scores" in result
    assert len(result["scores"]) == 2
    assert result["score"] == pytest.approx(sum(result["scores"]) / 2.0, abs=1e-4)