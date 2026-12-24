"""Recreate the first approved IBM replay update, then verify rollback after restart."""
import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from argus.evaluation import threshold_from_validation
from argus.ibm_registry import Registry, probabilities
from argus.utils import json_write
from scripts.adapt_ibm_phase2 import DAY, REPLAY_ROWS, SEED


def export(scaler, estimator, threshold):
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": estimator.coef_[0].tolist(), "intercept": float(estimator.intercept_[0]),
            "threshold": threshold}


def train(data, target):
    target.mkdir(exist_ok=False, parents=True)
    x, y, times, train, validation, test = [np.load(data/f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                          for name in ("features", "labels", "times", "train", "validation", "test")]
    scaler = StandardScaler().fit(x[train])
    before = SGDClassifier(loss="log_loss", alpha=0.0001, random_state=SEED, max_iter=15,
                           tol=None, average=True).fit(scaler.transform(x[train]), y[train])
    offset = (times[test] - times[test].min()) // DAY
    step0, step1 = (test[offset == day] for day in (0, 1))
    rng = np.random.default_rng(SEED)
    rng.choice(train, min(REPLAY_ROWS, len(train)), replace=False)  # Original PSI reference.
    replay = rng.choice(train, min(REPLAY_ROWS, len(train)), replace=False)
    update = rng.permutation(np.concatenate((step0, replay)))
    candidate = deepcopy(before).partial_fit(scaler.transform(x[update]), y[update])
    validation_x = scaler.transform(x[validation])
    recent_x = scaler.transform(x[step1])
    past = [model.predict_proba(validation_x)[:, 1] for model in (before, candidate)]
    recent = [model.predict_proba(recent_x)[:, 1] for model in (before, candidate)]
    metrics = {"recent_before": float(average_precision_score(y[step1], recent[0])),
               "recent_candidate": float(average_precision_score(y[step1], recent[1])),
               "historical_before": float(average_precision_score(y[validation], past[0])),
               "historical_candidate": float(average_precision_score(y[validation], past[1]))}
    metrics["historical_floor"] = metrics["historical_before"]
    payloads = [export(scaler, model, threshold_from_validation(y[validation], score))
                for model, score in zip((before, candidate), past)]
    db = Registry(target/"registry.sqlite")
    old = db.initialize(payloads[0])
    if not db.promote(old, payloads[1], **metrics):
        raise ValueError(f"Recreated candidate failed promotion: {metrics}")
    promoted, payload = db.active()
    sample = x[step1[:2048]]
    original = probabilities(payloads[0], sample)
    np.testing.assert_allclose(original, recent[0][:len(sample)], atol=2e-7)
    np.testing.assert_allclose(probabilities(payload, sample), recent[1][:len(sample)], atol=2e-7)
    np.savez(target/"probe.npz", x=sample, original=original)
    result = subprocess.run([sys.executable, "-m", "scripts.verify_ibm_rollback", "rollback",
                             str(target), promoted], check=True, capture_output=True, text=True)
    restored = json.loads(result.stdout)
    assert restored["version"] == old and db.active()[0] == old
    json_write(target/"verification.json", {"gate": metrics, "initial": old, "promoted": promoted,
               "rollback": restored, "scope": "IBM HI-Small first eligible replay promotion at window 3"})
    print(json.dumps(restored), flush=True)


def rollback(target, expected):
    db = Registry(target/"registry.sqlite")
    version = db.rollback(expected)
    reloaded, payload = Registry(target/"registry.sqlite").active()
    with np.load(target/"probe.npz", allow_pickle=False) as sample:
        score = probabilities(payload, sample["x"])
        np.testing.assert_array_equal(score, sample["original"])
    assert version == reloaded
    print(json.dumps({"version": version, "probe_rows": len(score), "bit_exact": True, "separate_process": True}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("verify", "rollback"))
    p.add_argument("target", type=Path)
    p.add_argument("expected", nargs="?")
    p.add_argument("--data", type=Path, default=Path("datasets/processed/ibm-hi-small-phase2"))
    args = p.parse_args()
    with threadpool_limits(limits=3):
        if args.operation == "verify":
            train(args.data, args.target)
        else:
            rollback(args.target, args.expected)
