"""Replay a single local stage on a bounded prefix of saved input."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from arka.config.loader import ConfigLoader
from arka.config.models import NearDedupConfig, ResolvedConfig
from arka.config.plan import dependencies, experiment_settings
from arka.pipeline.models import StageContext
from arka.pipeline.output import OutputWriter
from arka.pipeline.stage_builder import StageBuilder

PREVIEW_TYPES = (
    "length",
    "canary",
    "exact",
    "near",
    "sentence_variance",
    "language",
    "repetition",
)
LIMIT = 500


def _local(config):
    return (
        isinstance(config, dict)
        and config.get("type") in PREVIEW_TYPES
        and config.get("backend", "heuristic") == "heuristic"
    )


def _evaluate(config, records):
    from arka.studio_builder import restore_numeric_keys

    resolved = ResolvedConfig.model_validate(
        {
            "version": "1",
            "pipeline": [restore_numeric_keys(config)],
            "output": {"format": "jsonl", "path": "preview.jsonl"},
        }
    )
    cfg = resolved.pipeline[0]
    if isinstance(cfg, NearDedupConfig) and max(cfg.num_hashes, cfg.lsh_bands) > 1024:
        raise ValueError("Live preview supports up to 1024 hashes and bands.")
    with TemporaryDirectory(prefix="arka-stage-") as directory:
        root = Path(directory)
        (stage,) = StageBuilder(resolved, root).build()
        ctx = StageContext(
            run_id="preview",
            stage_name=stage.name,
            work_dir=root,
            config=resolved,
            executor_mode="local",
            max_workers=1,
        )
        kept = stage.run(records, ctx)
        # These stages return the original kept objects in order. Duplicate IDs
        # can occur, so match by object identity and consume drops in input order.
        survivors = {id(r) for r in kept}
        if len(survivors) == len(records):
            return [None] * len(records)
        reasons = pl.read_parquet(
            root / "dropped.parquet", columns=["drop_reason", "drop_detail"]
        ).rows()
        if len(reasons) + len(survivors) != len(records):
            raise ValueError("Preview output does not match input size")
        dropped = iter(reasons)
        return [None if id(r) in survivors else next(dropped) for r in records]


def _warning(plan, upstream, root, source):
    """Compare the draft prefix and its current input bytes to this run."""
    if not plan or not upstream or upstream.get("version") != "2":
        return "Unverified input. This preview uses a saved snapshot."
    prefix = upstream.get("pipeline")
    if not prefix or prefix[-1].get("id") != source:
        return "Manual sample. This is not the preceding stage in your draft."
    try:
        from arka.studio_builder import restore_numeric_keys

        # Connection secrets never enter the plan. Leave other references, including
        # model names and file paths, to the CLI's normal environment expansion.
        draft = deepcopy(upstream)
        models = draft.get("models", {})
        if not isinstance(models, dict):
            return "Unverified input. Check the draft model settings."
        for connection in [
            *models.values(),
            draft.get("decisions"),
            draft.get("embeddings"),
            *(entry["config"].get("decision_override") for entry in draft["pipeline"]),
        ]:
            if isinstance(connection, dict) and isinstance(
                connection.get("api_key"), str
            ):
                connection["api_key"] = "offline"
        for entry in draft["pipeline"]:
            entry["config"] = restore_numeric_keys(entry["config"])
        resolved = ConfigLoader().load_dict(draft)
        current = experiment_settings(resolved)
        saved = plan["settings"]
        if saved["pipeline"][: len(prefix)] != current["pipeline"] or any(
            saved.get(key) != value
            for key, value in current.items()
            if key not in ("pipeline", "output")
        ):
            return (
                "Stale input. Upstream settings differ from this run. Rerun to refresh."
            )
        # Avoid crawling model directories or rehashing large datasets while typing.
        size = 0
        for name in plan["dependencies"]:
            path = Path(name)
            if not path.is_file():
                return "Unverified input. Saved dependencies include a directory or missing file."
            size += path.stat().st_size
            if size > 8 * 1024 * 1024:
                return "Unverified input. Saved dependencies exceed the 8 MiB live check limit."
        if any(
            plan["dependencies"].get(path) != digest
            for path, digest in dependencies(resolved, root).items()
        ):
            return "Stale input. Input files have changed. Rerun to refresh."
    except (OSError, ValueError, KeyError):
        return "Unverified input. Check the draft and its source paths."
    return None


def preview(path, plan_path, source, stage, config, *, upstream=None, root=None):
    if not _local(config):
        raise ValueError("Only supported local stages can be previewed")
    baseline = None
    plan = None
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        names = plan["stages"]
        if (
            stage in names
            and names.index(stage) > 0
            and names[names.index(stage) - 1] == source
        ):
            for entry in plan["settings"]["pipeline"]:
                if (
                    entry.get("id") == stage
                    and _local(entry["config"])
                    and entry["config"]["type"] == config["type"]
                ):
                    baseline = entry["config"]
    frame = pl.scan_parquet(path, glob=False)
    total = frame.select(pl.len()).collect().item()
    writer = OutputWriter()
    records = [
        writer._storage_row_to_record(row)
        for row in frame.head(LIMIT).collect().iter_rows(named=True)
    ]
    after = _evaluate(config, records)
    before = _evaluate(baseline, records) if baseline else [None] * len(records)
    rows = []
    for record, old, new in zip(records, before, after, strict=True):
        row = {
            "id": record.id,
            "before": old[0] if old else None,
            "before_detail": old[1] if old else None,
            "reason": new[0] if new else None,
            "detail": new[1] if new else None,
            "payload": record.export_payload(),
        }
        rows.append(row)
    return {
        "rows": rows,
        "total": total,
        "baseline": baseline is not None,
        "warning": _warning(plan, upstream, root, source),
    }
