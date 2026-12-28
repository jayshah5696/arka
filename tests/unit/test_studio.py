from pathlib import Path

import polars as pl
import pytest

from arka.studio import Studio


def test_config_copy_cannot_replace_or_escape(tmp_path):
    app = Studio(tmp_path)
    app.save("one.yaml", "original")
    with pytest.raises(FileExistsError):
        app.save("one.yaml", "replacement")
    assert (tmp_path / "one.yaml").read_text() == "original"
    with pytest.raises(ValueError):
        app.save("../outside.yaml", "x")
    (tmp_path / "link.yaml").symlink_to(tmp_path.parent / "outside.yaml")
    with pytest.raises(ValueError):
        app.config("link.yaml")


def test_filtered_page_and_stage_boundary(tmp_path):
    app = Studio(tmp_path)
    folder = tmp_path / "runs/test/stages/filter"
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            "id": list(map(str, range(60))),
            "drop_reason": ["short", "long"] * 30,
            "payload_json": ["{}"] * 60,
        }
    ).write_parquet(folder / "dropped.parquet")
    page = app.records("test", "filter", "dropped", "short", "", 25)
    assert [r["id"] for r in page["rows"]] == ["50", "52", "54", "56", "58"]
    assert page["total"] == 30
    with pytest.raises(ValueError):
        app.records("test", "../filter", "data", "", "", 0)


def test_run_lifecycle(tmp_path):
    app = Studio(tmp_path)
    content = (Path("examples/00-local-chat.yaml")).read_text()
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds/00-chat.jsonl").write_bytes(
        Path("examples/seeds/00-chat.jsonl").read_bytes()
    )
    assert not app.check("version: nope", False)["ok"]
    assert app.check(content, True)["ok"]
    assert not (tmp_path / "runs").exists()
    app.save("experiment.yaml", content)
    app.launch("experiment.yaml", "test", False)
    with pytest.raises(ValueError, match="active"):
        app.launch("experiment.yaml", "second", False)
    assert app.process.wait(timeout=30) == 0
    state = app.state()
    assert state["runs"][0]["final_count"] == 1
    assert "Pipeline Summary" in state["log"]
    assert "\x1b" not in state["log"]
    assert (
        app.request("settings", {"run": "test"})["pipeline"][1]["id"] == "deduplicate"
    )
    with pytest.raises(ValueError, match="new run ID"):
        app.launch("experiment.yaml", "test", False)
    app.launch("experiment.yaml", "test", True)
    assert app.process.wait(timeout=30) == 0
    assert all(s["resumed"] for s in app.state()["runs"][0]["stage_yields"])


def test_stale_editor_cannot_launch_changed_config(tmp_path):
    app = Studio(tmp_path)
    app.save("experiment.yaml", "changed")
    with pytest.raises(ValueError, match="changed"):
        app.request(
            "launch",
            {
                "name": "experiment.yaml",
                "content": "old",
                "run": "new",
                "resume": False,
            },
        )
    assert app.process is None


def test_builder_preserves_unresolved_model_and_stage_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ARKA_API_KEY", "never-send-this")
    app = Studio(tmp_path)
    content = Path("examples/07-resume-debug.yaml").read_text()
    data = app.request("builder", {"content": content})
    assert "never-send-this" not in str(data)
    assert (
        data["schemas"]["length"]["properties"]["min_response_chars"]["default"] == 10
    )
    draft = data["draft"]
    draft["pipeline"].append(
        {"id": "short", "config": {"type": "length", "min_response_chars": 20}}
    )
    assert (
        app.request("builder", {"content": app.request("yaml", {"draft": draft})})[
            "draft"
        ]
        == draft
    )
    with pytest.raises(ValueError, match="duplicate"):
        app.request("builder", {"content": "pipeline: []\npipeline: []"})


def test_stage_preview_matches_saved_filter_without_mutating_run(tmp_path):
    app = Studio(tmp_path)
    (tmp_path / "seeds.jsonl").write_text(
        Path("examples/seeds/00-chat.jsonl").read_text() * 2
    )
    app.save(
        "demo.yaml",
        """version: '2'
pipeline:
- id: source
  config: {type: seed_source, path: seeds.jsonl}
- id: length
  config: {type: length, min_response_chars: 40}
output: {format: chatml, path: out.jsonl}
""",
    )
    app.launch("demo.yaml", "base", False)
    assert app.process.wait(timeout=30) == 0

    def snapshot():
        return {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}

    before = snapshot()
    args = {
        "run": "base",
        "source": "source",
        "stage": "length",
        "config": {"type": "length", "min_response_chars": 23},
    }
    result = app.request("preview", args)
    assert len(result["rows"]) == 2
    assert all(
        r["before"] == "response_too_short" and r["reason"] is None
        for r in result["rows"]
    )
    args["config"] = {"type": "exact"}
    assert [r["reason"] for r in app.request("preview", args)["rows"]] == [
        None,
        "exact_duplicate",
    ]
    assert before == snapshot()
    for config in (
        {"type": "prompt_based_generator"},
        {"type": "language", "backend": "decision"},
    ):
        with pytest.raises(ValueError, match="local"):
            app.request("preview", {**args, "config": config})
    with pytest.raises(ValueError):
        app.request("preview", {**args, "source": "../source"})
    path = tmp_path / "runs/base/stages/source/data.parquet"
    pl.concat([pl.read_parquet(path)] * 251).write_parquet(path)
    sample = app.request("preview", args)
    assert sample["total"] == 502
    assert len(sample["rows"]) == 500
    assert not sample["baseline"]
    with pytest.raises(ValueError, match="lsh_bands"):
        app.request("preview", {**args, "config": {"type": "near", "lsh_bands": 0}})
