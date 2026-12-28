import json
from pathlib import Path

import polars as pl
import pytest

from arka.config.models import NearDedupConfig
from arka.pipeline.output import OutputWriter
from arka.records.models import GroundedChunkRecord
from arka.studio import Studio
from arka.studio_preview import preview


@pytest.mark.parametrize("key", ["num_hashes", "shingle_size"])
def test_invalid_near_config(key):
    with pytest.raises(ValueError):
        NearDedupConfig.model_validate({key: 0})


def test_preview_preserves_chunk_context(tmp_path):
    chunk = GroundedChunkRecord.model_validate(
        {
            "id": "pdf1",
            "content_hash": "hash",
            "source": {"type": "pdf_chunk", "doc_id": "book", "chunk_id": "pdf1"},
            "lineage": {"root_id": "pdf1", "parent_ids": []},
            "payload": {
                "text": "Page one",
                "doc_id": "book",
                "chunk_idx": 0,
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": 8,
                "word_count": 2,
                "chunk_strategy": "page",
            },
            "scores": {},
            "config_hash": "config",
            "created_at": "now",
        }
    )
    path = tmp_path / "data.parquet"
    OutputWriter().write_parquet([chunk], path)
    result = preview(path, tmp_path / "plan.json", "pdf", "filter", {"type": "length"})
    assert result["rows"][0]["payload"]["text"] == "Page one"
    assert result["rows"][0]["reason"] is None


def test_preview_evidence_and_staleness(tmp_path):
    app = Studio(tmp_path)
    seed = tmp_path / "seeds.jsonl"
    seed.write_text(Path("examples/seeds/00-chat.jsonl").read_text() * 2)
    content = (
        Path("examples/00-local-chat.yaml")
        .read_text()
        .replace("./seeds/00-chat.jsonl", "seeds.jsonl")
    )
    app.save("demo.yaml", content)
    app.launch("demo.yaml", "demo", False)
    assert app.process.wait(timeout=20) == 0
    upstream = app.request("builder", {"content": content})["draft"]
    upstream["pipeline"] = upstream["pipeline"][:1]
    path = tmp_path / "runs/demo"

    def evaluate(cfg):
        return preview(
            path / "stages/source/data.parquet",
            path / "plan.json",
            "source",
            "deduplicate",
            cfg,
            upstream=upstream,
            root=tmp_path,
        )

    result = evaluate({"type": "exact"})
    first, last = result["rows"]
    assert not result["warning"]
    assert last["detail"] == "duplicate_of=" + first["id"]
    assert first["payload"]["turns"]
    assert (
        evaluate({"type": "repetition", "top_ngram_thresholds": {"2": 0.3}})["total"]
        == 2
    )
    seed.write_text("")
    assert evaluate({"type": "exact"})["warning"]
    upstream["pipeline"][0]["config"]["path"] = "other.jsonl"
    assert evaluate({"type": "exact"})["warning"]


def test_offline_preview_checks_decision_override_without_key(tmp_path, monkeypatch):
    from arka.config.loader import ConfigLoader
    from arka.config.plan import ExecutionPlan
    from arka.studio_preview import _warning

    monkeypatch.setenv("ARKA_OVERRIDE_KEY", "only-needed-to-create-the-plan")
    override = {"api_key": "${ARKA_OVERRIDE_KEY}", "model": "judge"}
    upstream = {
        "version": "2",
        "decisions": {
            "provider": "openai",
            "base_url": "https://example.test/v1",
            "model": "default",
            "api_key": "local",
        },
        "pipeline": [
            {"id": "source", "config": {"type": "seed_source", "path": "sample.jsonl"}},
            {
                "id": "language",
                "config": {
                    "type": "language",
                    "backend": "decision",
                    "decision_override": override,
                },
            },
        ],
        "output": {"path": "test.jsonl", "format": "chatml"},
    }
    (tmp_path / "sample.jsonl").write_text("original")
    plan = ExecutionPlan.build(
        ConfigLoader().load_dict(upstream), tmp_path, ["source", "language"]
    ).dump()
    monkeypatch.delenv("ARKA_OVERRIDE_KEY")
    assert _warning(plan, upstream, tmp_path, "language") is None
    assert override["api_key"] == "${ARKA_OVERRIDE_KEY}"
    override["model"] = "different"
    assert "Stale input" in _warning(plan, upstream, tmp_path, "language")


def test_offline_preview_checks_source_even_without_model_key(tmp_path, monkeypatch):
    from arka.config.loader import ConfigLoader
    from arka.config.plan import ExecutionPlan
    from arka.studio_preview import _warning

    source = tmp_path / "sample.jsonl"
    source.write_text("original")
    monkeypatch.setenv("ARKA_TEST_KEY", "only-needed-to-create-the-plan")
    monkeypatch.setenv("ARKA_TEST_SOURCE", source.name)
    upstream = {
        "version": "2",
        "models": {
            "writer": {
                "provider": "openai",
                "base_url": "https://example.test/v1",
                "model": "local",
                "api_key": "${ARKA_TEST_KEY}",
            }
        },
        "default_model": "writer",
        "pipeline": [
            {
                "id": "source",
                "config": {"type": "seed_source", "path": "${ARKA_TEST_SOURCE}"},
            }
        ],
        "output": {"path": "test.jsonl", "format": "chatml"},
    }
    plan = ExecutionPlan.build(
        ConfigLoader().load_dict(upstream), tmp_path, ["source"]
    ).dump()
    monkeypatch.delenv("ARKA_TEST_KEY")
    assert _warning(plan, upstream, tmp_path, "source") is None
    assert upstream["models"]["writer"]["api_key"] == "${ARKA_TEST_KEY}"
    source.write_text("changed")
    assert "Input files have changed" in _warning(plan, upstream, tmp_path, "source")
    monkeypatch.delenv("ARKA_TEST_SOURCE")
    assert "Unverified" in _warning(plan, upstream, tmp_path, "source")


def test_compare_matches_by_stage_and_counts_duplicates(tmp_path):
    from arka.studio_compare import compare_runs

    for name, hashes in {"a": ["x", "x", "y"], "b": ["y", "x", "z"]}.items():
        base = tmp_path / "runs" / name
        (base / "stages" / "out").mkdir(parents=True)
        (base / "report").mkdir()
        (base / "config.resolved.yaml").write_text(
            "version: '1'\npipeline: [{type: exact}]\nllm: {api_key: supersecret}"
        )
        (base / "report" / "run_report.json").write_text(
            json.dumps({"stage_yields": [{"stage": "out"}], "status": "completed"})
        )
        pl.DataFrame(
            {
                "content_hash": hashes,
                "id": hashes,
                "payload_json": ['{"instruction":"sample"}'] * 3,
            }
        ).write_parquet(base / "stages/out/data.parquet")
    result = compare_runs(Studio(tmp_path).local, "a", "b")
    assert result["lost"]["total"] == result["gained"]["total"] == 1
    assert result["lost"]["rows"][0]["id"] == "x"
    assert result["gained"]["rows"][0]["id"] == "z"
    assert result["plans"][0]["settings"]["pipeline"]["exact"]["type"] == "exact"
    assert "supersecret" not in str(result)
