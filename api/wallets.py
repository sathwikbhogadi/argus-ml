"""Read-only investigation access to recorded Elliptic++ wallet observations."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as ApiPath

Wallet = Annotated[str, ApiPath(pattern=r"^[A-Za-z0-9]{15,96}$")]
Model = Literal["logistic-17", "forest-17", "relation-sage-17", "temporal-sage-17"]


def router(path: Path, dependencies):
    routes = APIRouter(dependencies=dependencies)

    def connect():
        database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        database.row_factory = sqlite3.Row
        return database

    @routes.get("/wallet-models")
    def models():
        if not path.is_file():
            return []
        with closing(connect()) as database:
            return [{**dict(row), "calibrated": bool(row["calibrated"])}
                    for row in database.execute("SELECT * FROM models ORDER BY id")]

    @routes.get("/wallets/{address}")
    def score(address: Wallet, model: Annotated[Model, Query()] = "temporal-sage-17"):
        if not path.is_file():
            raise HTTPException(503, "Elliptic++ investigation artifacts are unavailable")
        with closing(connect()) as database:
            row = database.execute("""
                SELECT w.snapshot, w.evidence, p.risk, p.entropy, p.review, m.calibrated
                FROM wallets w JOIN predictions p ON w.wallet_row = p.wallet_row
                JOIN models m ON m.id = p.model WHERE w.address = ? AND p.model = ?
            """, (address, model)).fetchone()
        if row is None:
            raise HTTPException(404, "Wallet observation is unavailable for this model")
        return {"address": address, "model": model, "dataset": "Elliptic++",
                "snapshot": row["snapshot"], "risk": row["risk"], "uncertainty": row["entropy"],
                "calibrated": bool(row["calibrated"]), "review": bool(row["review"]),
                "evidence": json.loads(row["evidence"])}

    return routes
