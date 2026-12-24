"""Bounded local API for research models and human review."""

import logging
import os
import secrets
import sqlite3
import threading
from collections import Counter
from contextlib import asynccontextmanager, closing
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi import Path as ApiPath
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse

from api import ibm_batches, uploads, wallets
from argus import __version__
from argus.doctor import inspect
from argus.inference import Run, document
from argus.utils import now

TX = Annotated[str, ApiPath(pattern=r"^[0-9]{1,19}$")]
Identifier = Annotated[str, Field(pattern=r"^[0-9]{1,19}$")]
LOGGER = logging.getLogger(__name__)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Transaction(Input):
    transaction_id: Identifier


class Batch(Input):
    transaction_ids: list[Identifier] = Field(min_length=1, max_length=32)


class Review(Input):
    transaction_id: Identifier
    disposition: Literal["reviewed", "unconfirmed", "escalated"]
    note: str = Field(max_length=2000, default="")


class BodyLimit:
    def __init__(self, app, size: int = 16384):
        self.app = app
        self.size = size

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"] == uploads.UPLOAD_ROUTE):
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > self.size:
                await JSONResponse({"detail": "Request body exceeds 16 KiB"}, 413)(scope, receive, send)
                return
            body.extend(chunk)
            if not event.get("more_body", False):
                break
        delivered = False

        async def limited_receive():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, limited_receive, send)


def _database(path: Path):
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    return connection


def _init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_database(path)) as database, database:
        database.execute(
            """CREATE TABLE IF NOT EXISTS reviews (
                   id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, transaction_id TEXT NOT NULL,
                   disposition TEXT NOT NULL, note TEXT NOT NULL, reviewed_at TEXT NOT NULL
               )"""
        )
        database.execute("CREATE INDEX IF NOT EXISTS review_run_tx ON reviews(run_id, transaction_id, id)")


def create_app(
    run_path: Path | None = None, *, db_path: Path = Path("artifacts/argus.sqlite"),
    trust_local_pickle: bool = False, token: str | None = None, drift_path: Path | None = None,
    benchmark_path: Path | None = None, retrospective_path: Path | None = None,
    upload_dir: Path | None = None, ibm_model_dir: Path | None = None,
    phase2_path: Path | None = None,
    wallet_db: Path = Path("results/elliptic-plus-observed/investigation.sqlite"),
) -> FastAPI:
    run: Run | None = None

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal run
        _init_db(db_path)
        if run_path:
            try:
                run = Run(run_path, trust_local_pickle=trust_local_pickle)
            except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
                LOGGER.error("Run initialization failed (%s)", type(error).__name__)
        yield

    async def authorized(authorization: Annotated[str | None, Header()] = None) -> None:
        if token is not None and not secrets.compare_digest(
            (authorization or "").encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(401, "Authorization required", headers={"WWW-Authenticate": "Bearer"})

    app = FastAPI(title="ARGUS", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit)
    secured = [Depends(authorized)]
    import_root = upload_dir if upload_dir is not None else db_path.parent / "dataset-imports"
    import_lock = threading.Lock()
    app.include_router(ibm_batches.router(
        ibm_model_dir or Path("results/ibm-hi-small-phase2/inference"),
        import_root, db_path.parent / "ibm-batches", secured, import_lock))

    app.include_router(wallets.router(wallet_db, secured))

    def active() -> Run:
        if run is None:
            raise HTTPException(503, "No validated model run is loaded")
        return run

    def resolve(loaded: Run, identifier: str) -> int:
        transaction_id = int(identifier)
        try:
            loaded.row(transaction_id)
        except KeyError as error:
            raise HTTPException(404, "Transaction unavailable at the run cutoff") from error
        return transaction_id

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": run is not None}

    @app.get("/system", dependencies=secured)
    def system():
        return inspect()

    @app.get("/model/info", dependencies=secured)
    def info():
        return active().meta

    @app.get("/models", dependencies=secured)
    def models():
        return [run.meta] if run else []

    @app.get("/datasets", dependencies=secured)
    def datasets():
        return [run.data.manifest] if run else []

    @app.get(uploads.UPLOAD_ROUTE, dependencies=secured)
    def imported_datasets():
        return uploads.list_imports(import_root)

    @app.post(uploads.UPLOAD_ROUTE, dependencies=secured, status_code=201)
    async def import_dataset(request: Request):
        if not import_lock.acquire(blocking=False):
            raise HTTPException(429, "A dataset upload or batch is in progress")
        try:
            return await uploads.stage(request, import_root)
        finally:
            import_lock.release()

    @app.get("/experiments", dependencies=secured)
    def experiments():
        if run is None:
            return []
        return [{
            "model": run.meta, "splits": document(run.directory / "split_manifest.json"),
            "metrics": document(run.directory / "metrics.json"),
            "resources": document(run.directory / "resource_usage.json"),
        }]

    @app.get("/metrics", dependencies=secured)
    def metrics():
        return document(active().directory / "metrics.json")

    @app.get("/benchmarks", dependencies=secured)
    def benchmarks():
        return document(benchmark_path) if benchmark_path is not None and benchmark_path.is_file() else None

    @app.get("/benchmarks/phase2", dependencies=secured)
    def phase2():
        updated = Path("results/phase2-release/summary.json")
        artifact = phase2_path or (updated if updated.is_file() else Path("results/phase2-final/summary.json"))
        return document(artifact) if artifact.is_file() else {}

    @app.get("/benchmarks/retrospective", dependencies=secured)
    def retrospective():
        return document(retrospective_path) if retrospective_path is not None and retrospective_path.is_file() else None

    @app.get("/drift/events", dependencies=secured)
    def drift():
        return document(drift_path) if drift_path is not None and drift_path.is_file() else []

    @app.get("/drift/decisions", dependencies=secured)
    def drift_decisions():
        path = drift_path.with_name("decisions.json") if drift_path else None
        return document(path) if path is not None and path.is_file() else []

    @app.get("/overview", dependencies=secured)
    def overview():
        loaded = active()
        with closing(_database(db_path)) as database:
            reviewed = {row["transaction_id"] for row in database.execute(
                "SELECT DISTINCT transaction_id FROM reviews WHERE run_id = ?", (loaded.version,)
            )}
        reviewed_by_step = Counter(step for tx, step, _ in loaded.flags if str(tx) in reviewed)
        return {
            "analyzed_records": loaded.scored, "flagged_cases": len(loaded.flags),
            "review_backlog": len(loaded.flags) - sum(reviewed_by_step.values()),
            "model_version": loaded.version, "source": loaded.data.manifest["dataset"],
            "fixture": loaded.config.fixture, "cutoff": loaded.cutoff,
            "activity": [{**item, "reviewed": reviewed_by_step[item["step"]]} for item in loaded.activity],
        }

    @app.get("/investigations", dependencies=secured)
    def investigations(limit: Annotated[int, Query(ge=1, le=100)] = 25,
                       offset: Annotated[int, Query(ge=0)] = 0,
                       first: Annotated[int, Query(ge=1, le=49)] = 1,
                       last: Annotated[int, Query(ge=1, le=49)] = 49):
        loaded = active()
        if first > last:
            raise HTTPException(422, "Invalid snapshot range")
        flags = [row for row in loaded.flags if first <= row[1] <= last][offset:offset + limit]
        with closing(_database(db_path)) as database:
            reviewed = {row["transaction_id"] for row in database.execute(
                "SELECT DISTINCT transaction_id FROM reviews WHERE run_id = ?", (loaded.version,)
            )}
        return [{"transaction_id": str(tx), "step": step, "risk_score": risk,
                 "reviewed": str(tx) in reviewed} for tx, step, risk in flags]

    @app.get("/investigations/{identifier}", dependencies=secured)
    def investigation(identifier: TX):
        loaded = active()
        tx = resolve(loaded, identifier)
        with closing(_database(db_path)) as database:
            history = list(database.execute(
                """SELECT disposition, note, reviewed_at FROM reviews
                   WHERE run_id = ? AND transaction_id = ? ORDER BY id DESC LIMIT 100""",
                (loaded.version, str(tx)),
            ))
        return {"prediction": loaded.predict([tx])[0], "reviews": [dict(row) for row in history]}

    @app.get("/reports/investigations/{identifier}", dependencies=secured)
    def export_investigation(identifier: TX):
        report = investigation(identifier)
        report["explanation"] = active().explain(int(identifier))
        report["exported_at"] = now()
        report["purpose"] = "Research decision support for human review"
        return JSONResponse(report, headers={
            "Content-Disposition": f'attachment; filename="argus-investigation-{int(identifier)}.json"',
            "Cache-Control": "no-store",
        })

    @app.get("/graph/neighborhood/{identifier}", dependencies=secured)
    def neighborhood(
        identifier: TX,
        limit: Annotated[int, Query(ge=1, le=60)] = 25,
        first: Annotated[int, Query(ge=1, le=49)] = 1,
        last: Annotated[int, Query(ge=1, le=49)] = 49,
    ):
        if first > last:
            raise HTTPException(422, "Invalid snapshot range")
        loaded = active()
        return loaded.neighborhood(resolve(loaded, identifier), limit, first, last)

    @app.get("/explanations/{identifier}", dependencies=secured)
    def explanation(identifier: TX):
        loaded = active()
        return loaded.explain(resolve(loaded, identifier))

    def _timed_prediction(loaded: Run, identifiers: list[int]) -> list[dict]:
        start = perf_counter()
        result = loaded.predict(identifiers)
        elapsed = (perf_counter() - start) * 1000
        return [{**record, "inference_latency_ms": elapsed} for record in result]

    @app.post("/predict/transaction", dependencies=secured)
    def transaction(request: Transaction):
        loaded = active()
        return _timed_prediction(loaded, [resolve(loaded, request.transaction_id)])[0]

    @app.post("/predict/batch", dependencies=secured)
    def batch(request: Batch):
        loaded = active()
        return _timed_prediction(loaded, [resolve(loaded, tx) for tx in request.transaction_ids])

    @app.post("/predict/batch/csv", dependencies=secured)
    async def batch_csv(request: Request):
        from starlette.concurrency import run_in_threadpool

        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/csv":
            raise HTTPException(415, "Expected a text/csv request")
        try:
            identifiers = uploads.transaction_ids(await request.body())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        loaded = active()

        def score_csv():
            accepted = []
            rejected = []
            for line, identifier in enumerate(identifiers, 2):
                try:
                    accepted.append(resolve(loaded, identifier))
                except HTTPException:
                    rejected.append({"row": line, "transaction_id": identifier, "status": "unavailable"})
            predictions = [_timed_prediction(loaded, accepted[i:i + 32])
                           for i in range(0, len(accepted), 32)]
            return {"predictions": [item for group in predictions for item in group], "rejected": rejected}

        return await run_in_threadpool(score_csv)

    @app.post("/feedback/review", dependencies=secured)
    def review(request: Review):
        loaded = active()
        tx = resolve(loaded, request.transaction_id)
        with closing(_database(db_path)) as database, database:
            cursor = database.execute(
                """INSERT INTO reviews(run_id, transaction_id, disposition, note, reviewed_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (loaded.version, str(tx), request.disposition, request.note, now()),
            )
        return {"review_id": cursor.lastrowid, "transaction_id": str(tx),
                "disposition": request.disposition}

    return app


app = create_app(
    Path(os.environ["ARGUS_RUN"]) if os.environ.get("ARGUS_RUN") else None,
    db_path=Path(os.environ.get("ARGUS_DB", "artifacts/argus.sqlite")),
    trust_local_pickle=os.environ.get("ARGUS_TRUST_LOCAL_PICKLE") == "1",
    token=os.environ.get("ARGUS_API_TOKEN") or None,
    drift_path=Path(os.environ["ARGUS_DRIFT_EVENTS"]) if os.environ.get("ARGUS_DRIFT_EVENTS") else None,
    ibm_model_dir=Path(os.environ["ARGUS_IBM_MODELS"]) if os.environ.get("ARGUS_IBM_MODELS") else None,
    benchmark_path=Path(os.environ["ARGUS_BENCHMARK"]) if os.environ.get("ARGUS_BENCHMARK") else None,
    retrospective_path=(Path(os.environ["ARGUS_BENCHMARK_RETROSPECTIVE"])
                        if os.environ.get("ARGUS_BENCHMARK_RETROSPECTIVE") else None),
)
