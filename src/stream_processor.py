from __future__ import annotations

import argparse
import json
import logging
import platform
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore", message=".*valid feature names.*")

OUTPUT_COLUMNS = [
    "txn_id",
    "trans_date_trans_time",
    "amt",
    "category",
    "fraud_prob",
    "is_flagged",
    "risk_tier",
    "recommended_action",
    "latency_ms",
]

LOGGER = logging.getLogger("fraud_stream")


@dataclass(frozen=True)
class RuntimePaths:
    model: Path
    config: Path
    input_data: Path
    output: Path
    metrics_output: Path
    malformed_output: Path


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    required = {"features", "cutoffs", "tiers", "flagged_tiers", "night_hours"}
    missing = required - set(cfg)
    if missing:
        raise KeyError(f"risk_config.json is missing keys: {sorted(missing)}")
    if set(cfg["flagged_tiers"]) != {"Medium", "High"}:
        raise ValueError("Project contract requires flagged_tiers to be Medium + High.")
    return cfg


def load_pipeline(path: Path):
    return joblib.load(path)


def validate_contract(df: pd.DataFrame, cfg: dict[str, Any], require_labels: bool = False) -> None:
    required = set(cfg["features"]) | {"txn_id", "trans_date_trans_time", "amt", "category"}
    if require_labels:
        required.add("is_fraud")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input data is missing required columns: {sorted(missing)}")

    if (pd.to_numeric(df["amt"], errors="coerce") <= 0).any():
        raise ValueError("Data contract violation: amt must be > 0.")

    if not pd.to_numeric(df["hour"], errors="coerce").between(0, 23).all():
        raise ValueError("Data contract violation: hour must be between 0 and 23.")
    if not pd.to_numeric(df["day_of_week"], errors="coerce").between(0, 6).all():
        raise ValueError("Data contract violation: day_of_week must be between 0 and 6.")
    if not pd.to_numeric(df["is_night"], errors="coerce").isin([0, 1]).all():
        raise ValueError("Data contract violation: is_night must be 0/1.")
    if (pd.to_numeric(df["distance_km"], errors="coerce") < 0).any():
        raise ValueError("Data contract violation: distance_km must be >= 0.")


def _risk_tiers(scores: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    medium = float(cfg["cutoffs"]["medium"])
    high = float(cfg["cutoffs"]["high"])
    return np.where(scores >= high, "High", np.where(scores >= medium, "Medium", "Low"))


def score_batch(batch: pd.DataFrame, pipe, cfg: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """Score one batch. Timing covers feature selection, preprocessing, scoring and flagging."""
    started = time.perf_counter()
    features = batch[cfg["features"]]
    scores = pipe.predict_proba(features)[:, 1]
    tiers = _risk_tiers(scores, cfg)
    flagged = np.isin(tiers, cfg["flagged_tiers"]).astype("int8")
    actions = np.array([cfg["tiers"][tier] for tier in tiers], dtype=object)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    per_txn_ms = elapsed_ms / max(len(batch), 1)
    out = pd.DataFrame(
        {
            "txn_id": batch["txn_id"].astype(str).to_numpy(),
            "trans_date_trans_time": pd.to_datetime(batch["trans_date_trans_time"]).to_numpy(),
            "amt": batch["amt"].astype(float).to_numpy(),
            "category": batch["category"].astype(str).to_numpy(),
            "fraud_prob": scores.astype(float),
            "is_flagged": flagged,
            "risk_tier": tiers,
            "recommended_action": actions,
            "latency_ms": np.full(len(batch), per_txn_ms, dtype=float),
        }
    )
    return out[OUTPUT_COLUMNS], elapsed_ms


def _safe_rows(batch: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = cfg["features"] + ["txn_id", "trans_date_trans_time", "amt", "category"]
    missing_mask = batch[required].isna().any(axis=1)
    invalid = batch.loc[missing_mask].copy()
    valid = batch.loc[~missing_mask].copy()
    if not invalid.empty:
        invalid["error_reason"] = "missing required value"
    return valid, invalid


def iter_batches(df: pd.DataFrame, batch_size: int) -> Iterable[pd.DataFrame]:
    for start in range(0, len(df), batch_size):
        yield df.iloc[start : start + batch_size].copy()


def compute_metrics(labels: pd.DataFrame, scored: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    joined = scored.merge(labels[["txn_id", "is_fraud"]], on="txn_id", how="inner", validate="one_to_one")
    if len(joined) != len(scored):
        raise ValueError("Not every scored transaction could be matched to a label by txn_id.")

    y = joined["is_fraud"].astype(int).to_numpy()
    flagged = joined["is_flagged"].astype(int).to_numpy()
    blocked = (joined["risk_tier"] == "High").astype(int).to_numpy()
    scores = joined["fraud_prob"].astype(float).to_numpy()

    def binary_summary(pred: np.ndarray) -> dict[str, float | int]:
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "fpr": float(fpr),
            "false_alarms": fp,
            "false_alarms_per_1000": float(fp / len(y) * 1000.0),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "rate": float(pred.mean()),
        }

    return {
        "definition": "Flagged = Medium + High; blocked = High only.",
        "rows": int(len(joined)),
        "fraud_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, scores)),
        "flagged": binary_summary(flagged),
        "blocked_high_only": binary_summary(blocked),
        "cutoffs": cfg["cutoffs"],
    }


def replay_stream(paths: RuntimePaths, batch_size: int, replay_delay: float) -> dict[str, Any]:
    cfg = load_config(paths.config)
    pipe = load_pipeline(paths.model)
    df = pd.read_parquet(paths.input_data)
    validate_contract(df, cfg, require_labels=True)

    paths.output.parent.mkdir(parents=True, exist_ok=True)
    paths.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    paths.malformed_output.parent.mkdir(parents=True, exist_ok=True)
    paths.output.unlink(missing_ok=True)
    paths.malformed_output.unlink(missing_ok=True)

    label_frame = df[["txn_id", "is_fraud"]].copy()
    label_frame["txn_id"] = label_frame["txn_id"].astype(str)
    all_scored: list[pd.DataFrame] = []
    first_write = True

    for batch_number, batch in enumerate(iter_batches(df, batch_size), start=1):
        valid, invalid = _safe_rows(batch, cfg)
        if not invalid.empty:
            invalid.to_csv(paths.malformed_output, mode="a", header=not paths.malformed_output.exists(), index=False)
            LOGGER.error("Batch %s: logged %s malformed rows", batch_number, len(invalid))
        if valid.empty:
            continue

        scored, batch_ms = score_batch(valid, pipe, cfg)
        scored.to_csv(paths.output, mode="a", header=first_write, index=False)
        first_write = False
        all_scored.append(scored)
        LOGGER.info("Batch %s | rows=%s | batch_latency_ms=%.3f", batch_number, len(valid), batch_ms)
        if replay_delay > 0:
            time.sleep(replay_delay)

    if not all_scored:
        raise RuntimeError("No valid transactions were scored.")

    scored_all = pd.concat(all_scored, ignore_index=True)
    metrics = compute_metrics(label_frame, scored_all, cfg)
    with paths.metrics_output.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def benchmark_latency(
    input_data: Path,
    model_path: Path,
    config_path: Path,
    output_path: Path,
    warmup_batches: int,
    measured_batches: int,
    hardware_note: str,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    pipe = load_pipeline(model_path)
    df = pd.read_parquet(input_data)
    validate_contract(df, cfg, require_labels=False)

    rows: list[dict[str, Any]] = []
    for size in [1, 10, 50, 100]:
        needed = (warmup_batches + measured_batches) * size
        if len(df) < needed:
            reps = int(np.ceil(needed / len(df)))
            bench_df = pd.concat([df] * reps, ignore_index=True)
        else:
            bench_df = df

        cursor = 0
        for _ in range(warmup_batches):
            batch = bench_df.iloc[cursor : cursor + size]
            score_batch(batch, pipe, cfg)
            cursor += size

        samples = []
        for _ in range(measured_batches):
            batch = bench_df.iloc[cursor : cursor + size]
            _, elapsed_ms = score_batch(batch, pipe, cfg)
            samples.append(elapsed_ms)
            cursor += size

        arr = np.asarray(samples, dtype=float)
        rows.append(
            {
                "batch_size": size,
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
                "measured_batches": measured_batches,
                "warmup_batches_discarded": warmup_batches,
                "under_100ms_p95": bool(np.percentile(arr, 95) < 100.0),
                "hardware": hardware_note or platform.platform(),
                "python": platform.python_version(),
            }
        )

    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part 3 fraud stream processor and latency benchmark")
    parser.add_argument("--mode", choices=["stream", "benchmark"], required=True)
    parser.add_argument("--model", type=Path, default=Path("Models/fraud_pipeline.joblib"))
    parser.add_argument("--config", type=Path, default=Path("Models/risk_config.json"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/stream_results.csv"))
    parser.add_argument("--metrics-output", type=Path, default=Path("results/stream_metrics.json"))
    parser.add_argument("--malformed-output", type=Path, default=Path("results/malformed_rows.csv"))
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--replay-delay", type=float, default=0.0)
    parser.add_argument("--benchmark-output", type=Path, default=Path("results/latency_benchmark.csv"))
    parser.add_argument("--warmup-batches", type=int, default=20)
    parser.add_argument("--measured-batches", type=int, default=100)
    parser.add_argument("--hardware-note", type=str, default="")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")

    if args.mode == "stream":
        input_path = args.input or Path("Processed_Data/stream_test.parquet")
        metrics = replay_stream(
            RuntimePaths(
                model=args.model,
                config=args.config,
                input_data=input_path,
                output=args.output,
                metrics_output=args.metrics_output,
                malformed_output=args.malformed_output,
            ),
            batch_size=args.batch_size,
            replay_delay=args.replay_delay,
        )
        print(json.dumps(metrics, indent=2))
    else:
        input_path = args.input or Path("Processed_Data/sample_1000.parquet")
        table = benchmark_latency(
            input_data=input_path,
            model_path=args.model,
            config_path=args.config,
            output_path=args.benchmark_output,
            warmup_batches=args.warmup_batches,
            measured_batches=args.measured_batches,
            hardware_note=args.hardware_note,
        )
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
