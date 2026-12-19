"""Unified CLI for Flock's offline ML lab: tests, parity checks, benchmarks, training, and notebooks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as SkLogReg, Ridge as SkRidge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from threadpoolctl import threadpool_limits

ML_DIR = Path(__file__).resolve().parent
ROOT = ML_DIR.parent
CACHE = ML_DIR / ".cache" / "research"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ensemble import predict as predict_ensemble  # noqa: E402
from scratch import (  # noqa: E402
    KMeans,
    KNNClassifier,
    LinearRegression,
    LogisticRegressionOvR,
    PCA,
    Ridge,
    StandardScaler,
    accuracy,
    brier_score,
    expected_calibration_error,
    grouped_train_test_split,
    one_hot,
    r2,
    rmse,
    silhouette_score,
)


def run_cmd(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def ensure_research_cache(refresh: bool = False) -> None:
    needed = ["encounters.json", "ess_sweep.json", "dominance_eval.json", "trajectories.json"]
    if refresh or not all((CACHE / name).exists() for name in needed):
        run_cmd(["node", "ml/export_research.cjs"])


def cmd_test(_args: argparse.Namespace) -> None:
    run_cmd([sys.executable, "ml/test_scratch.py", "-v"])
    run_cmd([sys.executable, "ml/test_long.py", "-v"])
    run_cmd(["npm", "test"])
    print("\nAll Python ML and JavaScript engine tests passed.")


def cmd_verify(args: argparse.Namespace) -> None:
    ensure_research_cache(refresh=args.refresh_data)
    raw_js = (ROOT / "src" / "long-model.js").read_text(encoding="utf-8")
    match = re.search(r"const LongModel = (\{.*\});", raw_js)
    if not match:
        raise RuntimeError("Could not parse LongModel payload from src/long-model.js")
    payload = match.group(1)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    report = json.loads((ML_DIR / "long-metrics.json").read_text(encoding="utf-8"))
    if digest != report["model_sha256"]:
        raise AssertionError(
            f"SHA-256 mismatch between src/long-model.js ({digest}) and ml/long-metrics.json ({report['model_sha256']})"
        )

    long_model = json.loads(payload)
    dom = json.loads((CACHE / "dominance_eval.json").read_text(encoding="utf-8"))["rows"]
    x = np.array([r["features"] for r in dom], dtype=float)
    y = np.array([r["winner"] for r in dom], dtype=int)
    js_scores = np.array([r["js_scores"] for r in dom], dtype=float)
    py_scores = predict_ensemble(long_model, x)
    max_diff = float(np.max(np.abs(py_scores - js_scores)))
    if max_diff >= 1e-10:
        raise AssertionError(f"Long-horizon Python/JS parity exceeded 1e-10: {max_diff:.3e}")

    print(f"Long-model SHA-256 verified:       {digest[:16]}... (matches ml/long-metrics.json)")
    print(f"Python <-> JS parity ({len(dom)} worlds): max |diff| = {max_diff:.2e} (< 1e-10)")
    print(
        f"Fresh competitive check:           acc={accuracy(y, py_scores.argmax(axis=1)):.1%}, "
        f"brier={brier_score(y, py_scores):.3f}, ece={expected_calibration_error(y, py_scores):.3f}"
    )


def cmd_benchmark(args: argparse.Namespace) -> None:
    ensure_research_cache(refresh=args.refresh_data)
    enc = json.loads((CACHE / "encounters.json").read_text(encoding="utf-8"))["encounters"]
    traj = json.loads((CACHE / "trajectories.json").read_text(encoding="utf-8"))["rows"]
    dom = json.loads((CACHE / "dominance_eval.json").read_text(encoding="utf-8"))["rows"]

    wids = np.array([e["world_id"] for e in enc])
    tr, te = grouped_train_test_split(wids, test_size=0.25, seed=42)

    sa = one_hot([e["strategy_a"] for e in enc], 5)
    sb = one_hot([e["strategy_b"] for e in enc], 5)
    size_a = np.array([e["size_a"] for e in enc])
    size_b = np.array([e["size_b"] for e in enc])
    x_cls = np.hstack(
        [
            sa,
            sb,
            np.column_stack(
                [
                    size_a,
                    size_b,
                    size_a / (size_a + size_b),
                    (size_a >= size_b).astype(float),
                    [e["value"] for e in enc],
                    [e["cost"] for e in enc],
                ]
            ),
        ]
    )
    y_cls = np.array([e["label"] for e in enc], dtype=int)
    sc = StandardScaler().fit(x_cls[tr])
    x_tr, x_te = sc.transform(x_cls[tr]), sc.transform(x_cls[te])

    own_lr = LogisticRegressionOvR(lr=0.25, max_iter=500, l2=1e-3).fit(x_tr, y_cls[tr])
    sk_lr = OneVsRestClassifier(SkLogReg(max_iter=1000)).fit(x_tr, y_cls[tr])

    sub = np.random.default_rng(42).choice(len(tr), size=min(len(tr), 4000), replace=False)
    own_knn = KNNClassifier(k=15).fit(x_tr[sub], y_cls[tr][sub])
    sk_knn = SkKNN(n_neighbors=15).fit(x_tr[sub], y_cls[tr][sub])

    z_pay = np.array([e["payoff_vec"] for e in enc], dtype=float)
    y_pay = np.array([e["payoff_a"] for e in enc], dtype=float)
    no_fight = np.array([e["kind"] != "fight" for e in enc])[te]
    own_ols = LinearRegression(fit_intercept=False).fit(z_pay[tr], y_pay[tr])
    own_ridge = Ridge(alpha=1.0, fit_intercept=False).fit(z_pay[tr], y_pay[tr])
    sk_ridge = SkRidge(alpha=1.0, fit_intercept=False).fit(z_pay[tr], y_pay[tr])
    ridge_diff = float(np.max(np.abs(own_ridge.predict(z_pay[te]) - sk_ridge.predict(z_pay[te]))))

    x_path = StandardScaler().fit_transform(np.array([r["path"] for r in traj], dtype=float))
    pca = PCA(n_components=2).fit(x_path)
    km = KMeans(n_clusters=4, n_init=15, seed=12).fit(x_path)

    js_scores = np.array([r["js_scores"] for r in dom], dtype=float)
    y_dom = np.array([r["winner"] for r in dom], dtype=int)

    print("\n=== Flock ML Lab Benchmark (From-Scratch NumPy vs. scikit-learn) ===")
    print(f"1. Encounter classification (n_test={len(te):,}, world-grouped split):")
    print(f"   - NumPy LogReg OvR:  acc = {accuracy(y_cls[te], own_lr.predict(x_te)):.4f}")
    print(f"   - sklearn LogReg:    acc = {accuracy(y_cls[te], sk_lr.predict(x_te)):.4f}")
    print(f"   - NumPy k-NN (k=15): acc = {accuracy(y_cls[te], own_knn.predict(x_te)):.4f}")
    print(f"   - sklearn k-NN:      acc = {accuracy(y_cls[te], sk_knn.predict(x_te)):.4f}")
    print("2. Encounter payoff regression (4-feature physics basis):")
    p_ols = own_ols.predict(z_pay[te])
    p_ridge = own_ridge.predict(z_pay[te])
    print(f"   - NumPy OLS:         RMSE={rmse(y_pay[te], p_ols):.4f}, R2={r2(y_pay[te], p_ols):.4f}")
    print(
        f"   - NumPy Ridge:       RMSE={rmse(y_pay[te], p_ridge):.4f}, R2={r2(y_pay[te], p_ridge):.4f}, "
        f"R2(no-fight)={r2(y_pay[te][no_fight], p_ridge[no_fight]):.4f}, max|vs sklearn|={ridge_diff:.2e}"
    )
    print(f"3. Long-horizon dominance ({len(dom)} fresh competitive worlds, shipped NumPy MLP+HistGBM):")
    print(
        f"   - Accuracy={accuracy(y_dom, js_scores.argmax(axis=1)):.4f}, "
        f"Brier={brier_score(y_dom, js_scores):.4f}, ECE={expected_calibration_error(y_dom, js_scores):.4f}"
    )
    print(f"4. Trajectory clustering ({len(traj)} 20-day worlds):")
    print(
        f"   - NumPy PCA 2D variance={pca.explained_variance_ratio_.sum():.1%}, "
        f"NumPy KMeans++ (k=4) silhouette={silhouette_score(x_path, km.labels_):.4f}"
    )


def cmd_notebooks(args: argparse.Namespace) -> None:
    cmd = [sys.executable, "notebooks/build.py"]
    if args.refresh_data:
        cmd.append("--refresh-data")
    cmd.extend(args.names)
    run_cmd(cmd)


def cmd_train_short(_args: argparse.Namespace) -> None:
    run_cmd([sys.executable, "ml/train.py"])


def cmd_train_long(args: argparse.Namespace) -> None:
    run_cmd([sys.executable, "ml/dominance.py", args.stage])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("test", help="Run all Python ML parity/trainer tests and JS model tests.")

    p_verify = sub.add_parser("verify", help="Verify model SHA-256 and live Python<->JS parity.")
    p_verify.add_argument("--refresh-data", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Run from-scratch NumPy vs. scikit-learn benchmarks.")
    p_bench.add_argument("--refresh-data", action="store_true")

    p_nb = sub.add_parser("notebooks", help="Build and execute reproducible Jupyter notebooks.")
    p_nb.add_argument("names", nargs="*", help="Optional notebook stems to build.")
    p_nb.add_argument("--refresh-data", action="store_true")

    sub.add_parser("train-short", help="Retrain and verify the 20-day short-run browser models.")

    p_long = sub.add_parser("train-long", help="Retrain and evaluate the 64-feature dominance ensemble.")
    p_long.add_argument("stage", choices=["all", "train", "test", "evaluate"], default="all", nargs="?")

    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {
            "test": cmd_test,
            "verify": cmd_verify,
            "benchmark": cmd_benchmark,
            "notebooks": cmd_notebooks,
            "train-short": cmd_train_short,
            "train-long": cmd_train_long,
        }[args.command](args)


if __name__ == "__main__":
    main()
