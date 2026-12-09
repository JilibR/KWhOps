from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow

from tariff_agent.agent import _configure_mlflow, run_agent
from tariff_agent.pricing_tool import DEFAULT_CACHE_PATH, precompute_all_tiers

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval_cases.json"
DEFAULT_OUT_PATH = PROJECT_ROOT / "data" / "eval_results.json"

FALLBACK_CASES: list[dict[str, Any]] = [
    {
        "id": "kwh_5000",
        "prompt": "Compare electricity offers for 5000 kWh/year.",
    },
    {
        "id": "kwh_3500_fr",
        "prompt": "Quelle est l'offre électricité la moins chère pour 3500 kWh/an ?",
    },
]


def load_eval_cases(eval_path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load evaluation cases from JSON if present, otherwise use fallback cases."""
    if eval_path.exists():
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
        if isinstance(raw, list) and raw:
            return raw
    return FALLBACK_CASES


def main(
    refresh_cache: bool = False,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> None:
    """Run evaluation over precomputed tariff tiers and log metrics/artifacts to MLflow."""
    _configure_mlflow()

    if refresh_cache or not DEFAULT_CACHE_PATH.exists():
        precompute_all_tiers()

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
            prompt = case["prompt"]
            case_id = case.get("id", f"case_{idx}")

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