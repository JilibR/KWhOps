# KWhOps

**KWhOps** is a GenAIOps & AI Engineering project for Belgian energy tariff comparison (V-test data).  
It combines deterministic cost calculation, pre-computed consumption tiers, LangChain tool calling, and end-to-end observability with MLflow.

---

## Features

- **Deterministic Pricing Engine (`pricing_tool.py`)**: Normalizes Belgian V-test CSV data, filters the latest monthly snapshot, converts `c€/kWh` components into `€/kWh`, and validates offers with Pydantic.
- **Pre-Computed Tier Caching**: Pre-calculates annual and monthly cost rankings across 5 consumption tiers (`2000`, `3500`, `5000`, `7500`, `10000` kWh) into JSON (`data/tariffs_precomputed.json`) to avoid re-parsing CSV files on every query.
- **Tool-Calling Agent (`agent.py`)**: Uses LangChain (`ChatOpenAI` compatible with local Ollama or OpenAI endpoints) grounded strictly in tool outputs.
- **Evaluation & Observability (`evaluate.py` + MLflow)**: Tracks latency, non-empty response rates, evaluation artifacts, and nested LLM/tool spans in MLflow.

---

## Project Structure

```text
kwhops/
├── data/
│   ├── vtest.csv                  # Raw V-test tariff dataset
│   ├── tariffs_precomputed.json   # Generated 5-tier cost cache
│   ├── eval_cases.json            # Evaluation prompts
│   └── eval_results.json          # Evaluation outputs
├── src/
│   └── tariff_agent/
│       ├── config.py              # Pydantic settings (.env)
│       ├── pricing_tool.py        # CSV normalization, Pydantic models & tier precomputation
│       ├── agent.py               # LangChain agent + MLflow tracing
│       └── evaluate.py            # Batch evaluation & MLflow run logging
├── pyproject.toml
└── README.md