"""Local batch runs, progress, and bounded investigation exports."""

import json
import logging
import threading
from pathlib import Path
from textwrap import wrap
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from argus import ibm_scoring
from argus.utils import now

HEX = Annotated[str, ApiPath(pattern=r"^[0-9a-f]{32}$")]


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    model_id: Literal["logistic-local-17", "logistic-17"]


class BatchReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: int = Field(ge=1, le=5_500_000)
    disposition: Literal["reviewed", "unconfirmed", "escalated"]
    note: str = Field(default="", max_length=2000)


def report_pdf(lines: list[str]) -> bytes:
    def escape(value):
        slash = chr(92)
        return value.replace(slash, slash * 2).replace('(', slash + '(').replace(')', slash + ')')

    text = [line for entry in lines for line in (wrap(entry, 88) or [""])][:43]
    content = ("BT /F1 11 Tf 50 790 Td 16 TL " + " ".join(
        f"({escape(line)}) Tj T*" for line in text) + " ET").encode("ascii", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources "
            b"<< /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    ]
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, value in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{number} 0 obj\n".encode() + value + b"\nendobj\n")
    start = len(result)
    result.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(result)


def router(model_root: Path, imports: Path, jobs: Path, dependencies, work: threading.Lock):
    routes = APIRouter(dependencies=dependencies)

    def record(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise HTTPException(404, "Local record not found") from error

    @routes.get("/batch/models")
    def list_models():
        return ibm_scoring.models(model_root)

    @routes.post("/batch/jobs", status_code=202)
    def enqueue(request: Start, background: BackgroundTasks):
        imported = imports / request.dataset_id
        verified = record(imported / "manifest.json")
        source = imported / ("transactions.parquet" if verified.get("format") == "parquet"
                             else "transactions.csv")
        if not source.is_file() or verified["dataset"] != "ibm-aml":
            raise HTTPException(422, "Select a validated IBM AML dataset")
        try:
            checkpoint = ibm_scoring.model(model_root, request.model_id)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(503, "Selected model is unavailable") from error
        if not work.acquire(blocking=False):
            raise HTTPException(429, "A dataset upload or batch is in progress")
        try:
            identifier = uuid4().hex
            directory = jobs / identifier
            directory.mkdir(parents=True)
            value = {"id": identifier, "dataset_id": request.dataset_id, "model_id": request.model_id,
                     "rows": verified["rows"], "processed": 0, "state": "queued",
                     "stage": "Queued", "created_at": now()}
            ibm_scoring.atomic_json(directory / "job.json", value)
        except BaseException:
            work.release()
            raise

        def execute():
            try:
                ibm_scoring.analyze(source, directory, checkpoint)
            except ibm_scoring.ANALYSIS_ERRORS as error:
                logging.getLogger(__name__).error("Batch processing failed (%s)", type(error).__name__)
            finally:
                work.release()

        background.add_task(execute)
        return value

    @routes.get("/batch/jobs/{identifier}")
    def status(identifier: HEX):
        current = record(jobs / identifier / "job.json")
        if current["state"] in {"queued", "running"} and not work.locked():
            current.update(state="interrupted", stage="Interrupted before completion")
        return current

    @routes.get("/batch/jobs/{identifier}/graph/{row}")
    def graph(identifier: HEX, row: Annotated[int, ApiPath(ge=1, le=5_500_000)]):
        directory = jobs / identifier
        current = record(directory / "job.json")
        if current["state"] != "completed":
            raise HTTPException(409, "Batch is pending")
        return record(directory / f"graph-{row}.json")

    @routes.post("/batch/jobs/{identifier}/reviews")
    def review(identifier: HEX, values: BatchReview):
        directory = jobs / identifier
        current = record(directory / "job.json")
        if not any(hit["row"] == values.row for hit in current.get("review_queue", [])):
            raise HTTPException(404, "Case is outside this batch review queue")
        details = {**values.model_dump(), "reviewed_at": now()}
        ibm_scoring.atomic_json(directory / f"case-{values.row}-{uuid4().hex}.json", details)
        return details

    @routes.get("/batch/jobs/{identifier}/results.csv")
    def csv(identifier: HEX):
        directory = jobs / identifier
        if record(directory / "job.json")["state"] != "completed":
            raise HTTPException(409, "Batch is pending")
        return FileResponse(directory / "results.csv", media_type="text/csv",
                            filename=f"argus-{identifier}.csv")

    @routes.get("/batch/jobs/{identifier}/report.pdf")
    def pdf(identifier: HEX):
        current = record(jobs / identifier / "job.json")
        if current["state"] != "completed":
            raise HTTPException(409, "Batch is pending")
        lines = ["ARGUS | IBM AML investigation report", "", f"Batch {identifier}",
                 f"Model {current['model_id']}", f"Simulated transaction rows {current['rows']:,}",
                 f"Review recommendations {current['flagged']:,}", "",
                 "Model predictions are unverified investigation leads. IBM AML records are simulated.",
                 "Source row is a 1-based ordinal within this upload.",
                 "Top flagged rows (up to 25):"]
        lines.extend(f"Row {hit['row']}: probability estimate {hit['probability']:.6f}, "
                     f"predictive entropy {hit['uncertainty']:.6f}"
                     for hit in current["review_queue"][:25])
        return Response(report_pdf(lines), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="argus-{identifier}.pdf"'})

    return routes
