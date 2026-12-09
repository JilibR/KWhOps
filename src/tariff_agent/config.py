from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Local Ollama by default; override with cloud endpoint in production
    llm_base_url: str = Field(default="http://localhost:11434/v1")
    llm_api_key: str = Field(default="ollama")
    llm_model: str = Field(default="qwen3:1.7b")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # MLflow tracking server & registered regression model
    mlflow_tracking_uri: str = Field(default="http://127.0.0.1:5000")
    mlflow_experiment_name: str = Field(default="energy-tariff-agent")
    consumption_model_name: str = Field(default="household-kwh-regressor")
    consumption_model_alias: str = Field(default="champion")

    vtest_csv_path: str = "data/vtest.csv"


def get_settings() -> Settings:
    return Settings()