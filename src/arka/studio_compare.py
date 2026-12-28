"""Compare settings and final record multisets, including legacy runs."""

import json
from collections import Counter

import polars as pl
import yaml

from arka.core.paths import identifier


def _redact(value):
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items() if k != "api_key"}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _settings(local, run):
    path = local("runs", run, "plan.json")
    if path.exists():
        plan = json.loads(path.read_text())
        settings = plan["settings"]
        inputs = plan.get("dependencies")
    else:
        path = local("runs", run, "config.resolved.yaml")
        if not path.exists():
            return None
        settings = yaml.safe_load(path.read_text())
        inputs = None
    ordered = {}
    counts = Counter()
    for entry in settings.pop("pipeline", []):
        key = entry.get("id") or entry["type"]
        counts[key] += 1
        if counts[key] > 1:
            key += f"#{counts[key]}"
        ordered[key] = entry
    settings["pipeline"] = ordered
    settings["order"] = list(ordered)
    return {"settings": _redact(settings), "inputs": inputs}


def _records(local, run):
    report = json.loads(local("runs", run, "report", "run_report.json").read_text())
    if report.get("status") != "completed" or not report["stage_yields"]:
        return None
    stage = identifier(report["stage_yields"][-1]["stage"])
    data = local("runs", run, "stages", stage, "data.parquet")
    if not data.is_file():
        return None
    # Compare duplicate occurrences independently. IDs can change between runs.
    return (
        pl.scan_parquet(data, glob=False)
        .select("id", "payload_json", "content_hash")
        .with_columns(
            pl.col("content_hash").cum_count().over("content_hash").alias("occurrence")
        )
    )


def _difference(left, right, offset):
    keys = ["content_hash", "occurrence"]
    diff = left.join(right.select(keys), on=keys, how="anti", maintain_order="left")
    return {
        "total": diff.select(pl.len()).collect().item(),
        "rows": diff.slice(offset, 20).collect().to_dicts(),
    }


def compare_runs(local, baseline, candidate, offset=0):
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("Invalid comparison offset")
    runs = [identifier(baseline), identifier(candidate)]
    result = {"plans": [_settings(local, r) for r in runs]}
    a, b = (_records(local, r) for r in runs)
    if a is not None and b is not None:
        result["lost"] = _difference(a, b, offset)
        result["gained"] = _difference(b, a, offset)
    return result
