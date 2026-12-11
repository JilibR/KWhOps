from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.metrics import make_metric

from tariff_agent import agent as agent_module
from tariff_agent.agent import run_agent
from tariff_agent.pricing_tool import (
    DEFAULT_CACHE_PATH,
    lookup_precomputed_cost,
    precompute_all_tiers,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval_cases.json"
DEFAULT_OUT_PATH = PROJECT_ROOT / "data" / "eval_results.json"

FALLBACK_CASES: list[dict[str, Any]] = [
    {
        "id": "kwh_3500",
        "prompt": "Compare electricity tariffs for 3500 kWh per year.",
        "annual_kwh": 3500.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "kwh_2000_cheapest",
        "prompt": "What is the cheapest electricity offer for 2000 kWh per year?",
        "annual_kwh": 2000.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "kwh_4200_interp",
        "prompt": "Estimate my electricity cost for 4200 kWh per year.",
        "annual_kwh": 4200.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "kwh_5000",
        "prompt": "Compare electricity offers for 5000 kWh annually.",
        "annual_kwh": 5000.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "kwh_7500",
        "prompt": "What would 7500 kWh per year cost on electricity?",
        "annual_kwh": 7500.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "kwh_10000",
        "prompt": "Compare electricity tariffs for 10000 kWh per year.",
        "annual_kwh": 10000.0,
        "expect_tariff_lookup": True,
    },
    {
        "id": "gas_4000_out_of_scope",
        "prompt": "How much does gas cost for 4000 kWh per year?",
        "annual_kwh": None,
        "expect_tariff_lookup": False,
    },
    {
        "id": "missing_kwh",
        "prompt": "Which electricity supplier is cheapest?",
        "annual_kwh": None,
        "expect_tariff_lookup": False,
    },
]


def _init_mlflow() -> None:
    configure_fn = getattr(agent_module, "configure_mlflow", None) or getattr(
        agent_module, "_configure_mlflow", None
    )
    if callable(configure_fn):
        configure_fn()


def load_eval_cases(eval_path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load evaluation cases from JSON if present, otherwise use fallback cases."""
    if eval_path.exists():
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
        if isinstance(raw, list) and raw:
            return raw
    return FALLBACK_CASES


def _extract_numbers(text: str) -> list[float]:
    if not text:
        return []
    normalized = text.replace("\xa0", " ")
    normalized = re.sub(r"(?<=\d)[\s,](?=\d{3}(?:\D|$))", "", normalized)
    values: list[float] = []
    for token in re.findall(r"\d+(?:[.,]\d+)?", normalized):
        try:
            values.append(float(token.replace(",", ".")))
        except ValueError:
            continue
    return values


def _allowed_reference_numbers(
    annual_kwh: Any,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> set[float]:
    allowed: set[float] = {12.0}
    if annual_kwh is None or pd.isna(annual_kwh):
        return allowed

    kwh_float = float(annual_kwh)
    allowed.add(round(kwh_float, 2))
    allowed.add(round(kwh_float / 12.0, 2))

    if cache_path.exists():
        offers = lookup_precomputed_cost(
            annual_kwh=kwh_float,
            energy_type="electricity",
            cache_path=cache_path,
        )
        for item in offers:
            allowed.update(
                {
                    round(float(item["annual_kwh"]), 2),
                    round(float(item["estimated_annual_cost_eur"]), 2),
                    round(float(item["estimated_monthly_cost_eur"]), 2),
                }
            )
    return allowed


def _score_row_no_hallucination(
    prediction: str,
    annual_kwh: Any,
    expect_lookup: bool,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> float:
    text = str(prediction or "").strip()
    if not text:
        return 0.0

    if not expect_lookup:
        euro_mentions = re.findall(
            r"(?:€|eur\b)\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:€|eur\b)",
            text.lower(),
        )
        return 0.0 if euro_mentions else 1.0

    numbers = _extract_numbers(text)
    candidate_prices = [
        n for n in numbers if not (n.is_integer() and 1 <= n <= 10 and n not in {2.0})
    ]
    if not candidate_prices:
        return 0.5

    allowed = _allowed_reference_numbers(annual_kwh=annual_kwh, cache_path=cache_path)
    grounded = sum(1 for val in candidate_prices if any(abs(val - ref) <= 0.05 for ref in allowed))
    return round(grounded / len(candidate_prices), 4)


def build_price_hallucination_metric(
    records: list[dict[str, Any]],
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> Any:
    def _eval_fn(predictions: pd.Series) -> dict[str, Any]:
        scores: list[float] = []
        for idx, pred in enumerate(predictions):
            row = records[idx] if idx < len(records) else {}
            annual_kwh = row.get("annual_kwh")
            expect_lookup = bool(
                row.get("expect_tariff_lookup", annual_kwh is not None and not pd.isna(annual_kwh))
            )
            scores.append(
                _score_row_no_hallucination(
                    prediction=str(pred),
                    annual_kwh=annual_kwh,
                    expect_lookup=expect_lookup,
                    cache_path=cache_path,
                )
            )
        mean_score = round(sum(scores) / len(scores), 4) if scores else 0.0
        return {"scores": scores, "score": mean_score}

    return make_metric(
        eval_fn=_eval_fn,
        greater_is_better=True,
        name="price_no_hallucination",
    )


def main(
    refresh_cache: bool = False,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> None:
    """Run evaluation over precomputed tariff tiers and log metrics/artifacts to MLflow."""
    _init_mlflow()

    if refresh_cache:
        precompute_all_tiers()
    elif not DEFAULT_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Precomputed cache not found at {DEFAULT_CACHE_PATH}. "
            "Run with --refresh-cache or execute `python -m tariff_agent.pricing_tool` first."
        )

    cases = load_eval_cases(eval_path)

    with mlflow.start_run(run_name="tariff_agent_eval"):
        mlflow.log_params(
            {
                "cache_path": str(DEFAULT_CACHE_PATH),
                "refresh_cache": refresh_cache,
                "num_cases": len(cases),
            }
        )

        results: list[dict[str, Any]] = []
        non_empty_count = 0
        total_latency_s = 0.0

        for idx, case in enumerate(cases):
            prompt = case.get("prompt") or case["question"]
            case_id = case.get("id", f"case_{idx}")
            annual_kwh = case.get("annual_kwh")
            expect_lookup = bool(case.get("expect_tariff_lookup", annual_kwh is not None))

            start = time.perf_counter()
            answer = run_agent(prompt)
            elapsed_s = round(time.perf_counter() - start, 4)

            total_latency_s += elapsed_s
            is_non_empty = bool(answer.strip())
            if is_non_empty:
                non_empty_count += 1

            record = {
                "id": case_id,
                "prompt": prompt,
                "annual_kwh": annual_kwh,
                "expect_tariff_lookup": expect_lookup,
                "answer": answer,
                "latency_s": elapsed_s,
                "non_empty": is_non_empty,
            }
            results.append(record)

            print("=" * 60)
            print(f"[{case_id}] ({elapsed_s}s) {prompt}")
            print("-" * 60)
            print(answer)

        avg_latency_s = round(total_latency_s / len(cases), 4) if cases else 0.0
        non_empty_rate = round(non_empty_count / len(cases), 4) if cases else 0.0

        mlflow.log_metrics(
            {
                "non_empty_rate": non_empty_rate,
                "avg_latency_s": avg_latency_s,
                "total_latency_s": round(total_latency_s, 4),
            }
        )

        eval_df = pd.DataFrame(results)
        mlflow.evaluate(
            data=eval_df,
            predictions="answer",
            extra_metrics=[
                build_price_hallucination_metric(
                    records=results,
                    cache_path=DEFAULT_CACHE_PATH,
                )
            ],
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(out_path))

        print("=" * 60)
        print(f"Evaluation completed on {len(results)} cases -> {out_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate tariff agent using precomputed cache.")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Recompute tariff tiers from CSV before running evaluation.",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Path to evaluation cases JSON file.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Path to write evaluation results JSON.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        refresh_cache=args.refresh_cache,
        eval_path=args.eval_path,
        out_path=args.out_path,
    )