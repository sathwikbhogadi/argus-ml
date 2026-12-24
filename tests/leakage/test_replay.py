import sqlite3

from argus.config import Experiment
from argus.continual import adapt
from argus.inference import Run, document
from argus.streaming import replay
from argus.training import train


def test_replay_is_idempotent_and_delays_labels(raw, tmp_path):
    config = Experiment(raw=str(raw), results=str(tmp_path / "runs"), fixture=True)
    directory = train(config, final=True)
    run = Run(directory, trust_local_pickle=True)
    path = tmp_path / "stream.sqlite"
    first = replay(run, path, delay=2)
    second = replay(run, path, delay=2)
    assert first["predictions"] == second["predictions"] == 608
    assert first["checkpoint"] == 49
    with sqlite3.connect(path) as database:
        assert database.execute(
            """SELECT COUNT(*) FROM delayed_labels l JOIN predictions p
               ON l.model = p.model AND l.tx_id = p.tx_id
               WHERE l.available_step != p.step + 2"""
        ).fetchone() == (0,)


def test_adaptation_candidates_obey_delayed_label_and_gate_boundaries(raw, tmp_path):
    config = Experiment(raw=str(raw), results=str(tmp_path), fixture=True)
    directory = adapt(config, periodicity=2, delay=2)
    decisions = document(directory / "decisions.json")
    fitted = [decision for decision in decisions if "latest_fit_snapshot" in decision]
    assert fitted
    for row in fitted:
        assert row["latest_fit_snapshot"] < row["recent_window"][0]
        assert row["available_label_cutoff"] == row["step"] - 2
        if row["decision"] == "promoted":
            assert row["candidate_recent"]["ap"] > row["incumbent_recent"]["ap"]
