from pathlib import Path

import pandas as pd

from tariff_agent.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_clean_vtest_csv(csv_path: str | Path | None = None, sep: str = ";") -> pd.DataFrame:
    raw_path = Path(csv_path or get_settings().vtest_csv_path)
    path = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path

    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header = next((i for i, l in enumerate(lines[:30]) if "Maand" in l and "Energietype" in l), 1)

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", header=header)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_clean_vtest_csv()
    out_path = Path(get_settings().vtest_csv_path)
    out_path = out_path if out_path.is_absolute() else PROJECT_ROOT / out_path
    df.to_csv(out_path, sep=";", index=False, encoding="utf-8-sig")
    print("Fichier mis à jour :", out_path, df.shape)
    print(df.shape)
    print(df.head())