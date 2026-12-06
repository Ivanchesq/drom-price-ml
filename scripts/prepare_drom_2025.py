from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = (
    "https://huggingface.co/datasets/zavzyatiy/"
    "cars_from_drom.ru_archive_2007-2025/resolve/main/"
    "drom_archive_2007-2025_full_27-07-2025.csv"
)
FULL_PATH = ROOT / "data" / "drom_full.csv"
OUTPUT_PATH = ROOT / "data" / "drom_2025.csv"
DATE_COLUMN = "Дата размещения объявления"
KEEP_COLUMNS = [
    "Название машины",
    "Год",
    DATE_COLUMN,
    "Цена",
    "Объем двигателя",
    "Тип двигателя",
    "Мощность",
    "Коробка передач",
    "Привод",
    "Пробег",
    "Руль",
    "Цвет",
    "Тип кузова",
    "Макро-регион",
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".part")
    print(f"download {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "mlops-drom-homework"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as file:
        downloaded = 0
        while True:
            block = response.read(8 * 1024 * 1024)
            if not block:
                break
            file.write(block)
            downloaded += len(block)
            print(f"downloaded_mb={downloaded / 1024 / 1024:.0f}", flush=True)
    temporary.replace(dest)


def filter_year(source: Path, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".part")
    if temporary.exists():
        temporary.unlink()
    kept = 0
    header = True
    for chunk in pd.read_csv(source, usecols=KEEP_COLUMNS, chunksize=200_000, low_memory=False):
        listed = chunk[DATE_COLUMN].astype(str).str.strip()
        part = chunk.loc[listed.str.startswith("2025")]
        if part.empty:
            continue
        part.to_csv(temporary, mode="a", header=header, index=False)
        header = False
        kept += len(part)
        print(f"kept={kept}", flush=True)
    if kept == 0:
        raise SystemExit("В архиве не нашлось объявлений за 2025 год")
    temporary.replace(dest)
    return kept


def main() -> None:
    if not FULL_PATH.exists() or FULL_PATH.stat().st_size < 1_000_000_000:
        download(SOURCE_URL, FULL_PATH)
    kept = filter_year(FULL_PATH, OUTPUT_PATH)
    FULL_PATH.unlink(missing_ok=True)
    print(f"saved={OUTPUT_PATH} rows={kept}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Ошибка подготовки данных: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc