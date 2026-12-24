"""Bounded CSV inputs and staged research-dataset ingestion."""

import csv
import io
import json
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from argus.data.adapters import ibm_aml
from argus.utils import json_write, now

UPLOAD_ROUTE = "/datasets/imports"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_BATCH_ROWS = 500


def transaction_ids(body: bytes) -> list[str]:
    try:
        reader = csv.reader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, None) != ["transaction_id"]:
            raise ValueError("CSV header must be transaction_id")
        ids = []
        for row in reader:
            if len(row) != 1 or len(ids) >= MAX_BATCH_ROWS:
                raise ValueError("CSV must have one column and at most 500 rows")
            value = row[0].strip()
            if not value.isascii() or not value.isdecimal() or not 1 <= len(value) <= 19:
                raise ValueError("Transaction identifiers must contain 1 to 19 ASCII digits")
            ids.append(value)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Expected a UTF-8 CSV file") from error
    if not ids:
        raise ValueError("CSV must include at least one transaction identifier")
    return ids


def list_imports(root: Path) -> list[dict]:
    if not root.is_dir():
        return []
    paths = sorted(root.glob("*/manifest.json"), key=lambda path: path.stat().st_mtime,
                   reverse=True)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths[:50]]


async def stage(request: Request, root: Path) -> dict:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    extension = {"text/csv": "csv", "application/vnd.apache.parquet": "parquet"}.get(content_type)
    if extension is None:
        raise HTTPException(415, "Upload an IBM AML transaction CSV or canonical Parquet")
    identifier = uuid4().hex
    directory = root / identifier
    directory.mkdir(parents=True, exist_ok=False)
    temporary = directory / f"transactions.pending.{extension}"
    final = directory / f"transactions.{extension}"
    index = directory / "manifest.json"
    total = 0
    committed = False
    try:
        with temporary.open("xb") as target:
            async for block in request.stream():
                total += len(block)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Dataset exceeds the 512 MiB upload limit")
                target.write(block)
        if not total:
            raise HTTPException(422, "Dataset is empty")
        try:
            _, manifest = await run_in_threadpool(ibm_aml.load, temporary)
        except (ValueError, OSError) as error:
            raise HTTPException(422, "Dataset does not match the expected IBM AML schema") from error
        final_manifest = {**manifest, "import_id": identifier, "uploaded_at": now(), "size_bytes": total,
                          "format": extension, "provenance": "operator-supplied; publisher origin is not attested"}
        temporary.replace(final)
        json_write(index, final_manifest)
        committed = True
        return final_manifest
    finally:
        if not committed:
            for path in (temporary, final, index):
                path.unlink(missing_ok=True)
            directory.rmdir()
