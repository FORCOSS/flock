"""Reproduce the fixed long-horizon experiment without using test data for selection."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from ensemble import fit, predict
from scenarios import PROTOCOL, ROOT, prepare
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1]
MODEL = BASE / "src/long-model.js"
REPORT = BASE / "ml/long-metrics.json"
FROZEN = ROOT / "frozen.json"


def node(script, *args):
    subprocess.run(["node", f"ml/{script}.cjs", *args], cwd=BASE, check=True)


def generate(split):
    prepare(split)
    node("extract", split)
    node("batch", split)


def read(split):
    file = ROOT / f"{split}.jsonl"
    labels = json.loads(file.with_suffix(".jsonl.labels").read_text())
    with file.open() as configs, file.with_suffix(".jsonl.features").open() as features:
        rows = [json.loads(row) for row in configs]
        x = np.asarray([json.loads(line) for line in features])
    assert len(labels) == len(rows) == sum(n for _, n in PROTOCOL[split])
    assert np.array_equal(x[:, 0], [r["seed"] for r in rows])
    assert x.shape[1] == 65 and np.isfinite(x).all()
    outcomes = [labels[str(row["seed"])] for row in rows]
    assert all(len(v) == 1 + 2 * r["repeats"] for v, r in zip(outcomes, rows))
    assert all(0 <= v < 5 for values in outcomes for v in values)
    return x[:, 1:], np.array([r["profile"] for r in rows]), outcomes


def calibrate(x, profiles, outcomes, model):
    scores = predict(model, x)
    truth = np.array([r[0] for r in outcomes])
    competitive = (x[:, 17:22] > 0).sum(axis=1) > 1
    cuts = []
    for k in range(5):
        bucket = np.sort(scores[competitive & (truth == k), k])
        rank = int(np.ceil(0.9 * (len(bucket) + 1)))
        cuts.append(float(bucket[-rank]) if rank <= len(bucket) else 0.0)
    confidence = 0.8
    for i in range(50, 100, 5):
        use = competitive & (profiles == "natural") & (scores.max(axis=1) >= i / 100)
        if use.sum() >= 50 and np.mean(scores[use].argmax(axis=1) == truth[use]) >= 0.9:
            confidence = i / 100
            break
    return {"cuts": cuts, "confidence": confidence}


def shortlist(scores, present, cuts):
    chosen = scores.argmax(axis=1)
    result = np.eye(5, dtype=bool)[chosen]
    margin = np.where(result | (scores <= 0), -np.inf, scores - cuts)
    rows = (margin.max(axis=1) >= 0) & (present > 1)
    result[rows, margin[rows].argmax(axis=1)] = True
    return result


def summarize(scores, y, selected, initial, confidence):
    n = len(y)
    top = scores.argmax(axis=1)
    correct = top == y
    confident = scores.max(axis=1) >= confidence
    acc = correct.mean()
    radius = 1.96 * np.sqrt(acc * (1 - acc) / n + 1.96**2 / (4 * n * n))
    ci = (acc + 1.96**2 / (2 * n) + np.array([-radius, radius])) / (1 + 1.96**2 / n)
    error = correct - scores.max(axis=1)
    bins = np.minimum((scores.max(axis=1) * 10).astype(int), 9)
    f1 = [
        2 * ((top == k) & (y == k)).sum() / max(1, (top == k).sum() + (y == k).sum())
        for k in range(5)
    ]
    return {
        "n": n,
        "accuracy": acc,
        "ci95": ci.tolist(),
        "macro_f1": np.mean(f1),
        "initial_share_baseline": (initial.argmax(axis=1) == y).mean(),
        "brier": np.mean(np.sum((scores - np.eye(5)[y]) ** 2, axis=1)),
        "log_loss": -np.log(np.maximum(scores[np.arange(n), y], 1e-12)).mean(),
        "calibration_error": np.abs(np.bincount(bins, error)).sum() / n,
        "confident_n": int(confident.sum()),
        "confident_coverage": confident.mean(),
        "confident_accuracy": correct[confident].mean() if confident.any() else None,
        "set_coverage": selected[np.arange(n), y].mean(),
        "mean_set_size": selected.sum(axis=1).mean(),
    }


def train():
    x, _, outcomes = read("train")
    # Each world has one vote plus five additional day-zero votes where available.
    counts = np.asarray([np.bincount(values[:6], minlength=5) for values in outcomes])
    repeated = np.array([len(row) > 1 for row in outcomes])
    assert repeated.sum() == 4000 and counts.sum() == 46000
    model = fit(x, counts)
    model.update(calibrate(*read("validation"), model))
    payload = json.dumps(model, separators=(",", ":"), allow_nan=False)
    FROZEN.write_text(payload)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    (ROOT / "frozen.sha256").write_text(digest)
    print("Frozen model", digest, flush=True)


def evaluate():
    payload = FROZEN.read_text()
    digest = hashlib.sha256(payload.encode()).hexdigest()
    assert digest == (ROOT / "frozen.sha256").read_text()
    model = json.loads(payload)
    x, profiles, outcomes = read("test")
    scores = predict(model, x)
    truth = np.array([row[0] for row in outcomes])
    initial = x[:, 17:22]
    present = (initial > 0).sum(axis=1)
    chosen = shortlist(scores, present, model["cuts"])
    slices = {name: (profiles == name) & (present > 1) for name, _ in PROTOCOL["test"]}
    slices.update({f"present_{n}": (profiles == "natural") & (present == n) for n in range(2, 6)})
    report = {
        "model_sha256": digest,
        "confidence": model["confidence"],
        "thresholds": model["cuts"],
    }
    for name, use in slices.items():
        report[name] = summarize(
            scores[use], truth[use], chosen[use], initial[use], model["confidence"]
        )
    # These are descriptive repeat-agreement rates, never used for fitting or selection.
    repeated = np.array([row for row in read("train")[2] if len(row) > 1])
    report["repeat_agreement"] = {
        "start": (repeated[:, 1:6] == repeated[:, :1]).mean(),
        "day5": (repeated[:, 6:] == repeated[:, :1]).mean(),
    }
    parity = ROOT / "long-parity.json"
    parity.write_text(json.dumps([x.tolist(), scores.tolist(), chosen.tolist()]))
    node("verify-long")
    summary = {
        k: {name: report[k][name] for name in ("n", "accuracy", "set_coverage")}
        for k in slices
        if k.startswith("present_")
    }
    MODEL.write_text(
        "// Generated from synthetic Flock worlds by ml/dominance.py\n"
        f"const LongModel = {payload};\n"
        f"const LongResults = {json.dumps(summary, allow_nan=False)};\n"
        'if (typeof module !== "undefined") module.exports = LongModel;\n'
    )
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["natural"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["all", "train", "test", "evaluate"], default="all", nargs="?"
    )
    stage = parser.parse_args().stage
    with threadpool_limits(limits=1):
        if stage == "all":
            generate("train")
            generate("validation")
        if stage in ("all", "train"):
            train()
        if stage in ("all", "test"):
            assert FROZEN.exists()
            generate("test")
        if stage in ("all", "test", "evaluate"):
            evaluate()
