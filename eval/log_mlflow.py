"""Log finished eval runs to MLflow: one MLflow run per run file.

Usage:
    python eval/log_mlflow.py results/demo_local.jsonl results/demo_gemini.jsonl
    python eval/log_mlflow.py results/bird_rules.jsonl --exclude bird_701 --experiment bird150
    mlflow ui --backend-store-uri sqlite:///mlflow.db       # then open http://localhost:5000

Each MLflow run gets the run file's config as params (model, engine, server URL, commit, ...),
the same headline numbers as analyze.py as metrics (accuracy with its bootstrap CI, latency,
tokens, status counts), and the run file itself as an artifact. Logging a file again creates a
new MLflow run; nothing is overwritten.

MLflow is only needed here, not by the agent or run_eval.py, so it can live in its own
environment. The tracking store is MLFLOW_TRACKING_URI, or sqlite:///mlflow.db by default.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# With `python -I` the script's folder is not on sys.path, so add it before importing analyze.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import load_run, prepare_run, status_counts, summarise  # noqa: E402

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "analyst-agent-eval"


def run_params(rows: list[dict], path: Path) -> dict[str, str]:
    """The run file's config, as MLflow params (strings; None becomes 'none').

    A file resumed after a commit holds rows from more than one commit; that is allowed
    (run_eval.py --resume already checked the settings match) and every commit is logged.
    Any other difference between rows is refused.
    """
    settings = {
        repr(sorted((k, v) for k, v in r.get("config", {}).items() if k != "git_commit"))
        for r in rows
    }
    if len(settings) > 1:
        raise ValueError(f"{path.name} mixes rows from different configs; log one config per file.")
    config = dict(rows[0].get("config", {})) if rows else {}
    commits = sorted({str(r.get("config", {}).get("git_commit")) for r in rows})
    if "git_commit" in config:
        config["git_commit"] = ",".join(commits)
    params = {key: "none" if value is None else str(value) for key, value in config.items()}
    params["run_file"] = path.name
    return params


def run_metrics(rows: list[dict]) -> dict[str, float]:
    """Headline numbers from analyze.summarise, plus how each question ended."""
    summary = summarise(rows)
    metrics = {key: float(value) for key, value in summary.items() if value is not None}
    metrics.update({f"status_{name}": float(n) for name, n in status_counts(rows).items()})
    return metrics


def prepare(path: Path, exclude: set[str]) -> tuple[list[dict], dict[str, str], dict[str, float]]:
    """Read one run file and return (rows, params, metrics). No MLflow needed."""
    rows, excluded, collapsed = prepare_run(load_run(path), exclude)
    if not rows:
        raise ValueError(f"{path} has no rows left to log.")
    params = run_params(rows, path)
    params["excluded"] = ",".join(excluded) or "none"
    params["collapsed_duplicates"] = ",".join(collapsed) or "none"
    return rows, params, run_metrics(rows)


def log_run(path: Path, exclude: set[str], experiment: str) -> str:
    """Log one run file to the active tracking store; return the MLflow run id."""
    import mlflow

    rows, params, metrics = prepare(path, exclude)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=path.stem) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({key: params.get(key, "none") for key in ("model", "engine")})
        mlflow.log_artifact(str(path))
        return run.info.run_id


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, nargs="+", help="run files written by run_eval.py")
    parser.add_argument("--exclude", nargs="*", default=[], help="question ids to leave out")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument(
        "--tracking-uri", default=None, help="default: $MLFLOW_TRACKING_URI or sqlite:///mlflow.db"
    )
    args = parser.parse_args(argv)

    import mlflow

    uri = args.tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    for path in args.runs:
        run_id = log_run(path, set(args.exclude), args.experiment)
        print(f"Logged {path} as MLflow run {run_id}")
    print(f"View them: mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    main()
