"""Кладёт data/drom_2025.csv в S3. Если файла нет, сначала готовит срез 2025 года
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_drom_2025 import OUTPUT_PATH, main as prepare_main  # noqa: E402
from src.preprocessing import resolve_bucket_and_key, s3_client  # noqa: E402


def ensure_bucket(client, bucket: str) -> None:
    from botocore.exceptions import ClientError

    try:
        client.head_bucket(Bucket=bucket)
        return
    except ClientError:
        pass
    try:
        client.create_bucket(Bucket=bucket)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not OUTPUT_PATH.exists():
        prepare_main()
    payload = OUTPUT_PATH.read_bytes()
    head = payload[:200].decode("utf-8-sig", errors="replace")
    if not head.startswith("Название машины,"):
        raise SystemExit("data/drom_2025.csv не похож на срез объявлений Дрома")
    try:
        bucket, key = resolve_bucket_and_key()
        client = s3_client()
        ensure_bucket(client, bucket)
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload,
            ContentType="text/csv; charset=utf-8",
        )
    except Exception as exc:
        print(f"Ошибка записи в S3: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"uploaded s3://{bucket}/{key} bytes={len(payload)}")


if __name__ == "__main__":
    main()