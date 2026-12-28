import signal
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from arka.studio import Studio


def test_workspace_only_lists_supported_config_filenames(tmp_path):
    app = Studio(tmp_path)
    for filename in (
        ".pre-commit-config.yaml",
        "_draft.yaml",
        "with space.yaml",
        "ok.yml",
        "00-demo.yaml",
        "notes.txt",
    ):
        (tmp_path / filename).write_text("version: '2'")
    (tmp_path / "link.yaml").symlink_to(tmp_path / "ok.yml")
    (tmp_path / "folder.yaml").mkdir()
    assert app.state()["configs"] == ["00-demo.yaml", "ok.yml"]
    app.close()


def test_installed_view_protects_actions_and_serves_assets(tmp_path):
    with subprocess.Popen(
        [
            str(Path(sys.executable).with_name("arka")),
            "view",
            "--project",
            str(tmp_path),
            "--no-open",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            url, token = server.stdout.readline().strip().split("/#")
            with httpx.Client(base_url=url, trust_env=False) as client:
                page = client.get("/")
                assert (
                    "frame-ancestors 'none'" in page.headers["content-security-policy"]
                )
                for asset in (
                    "builder.js",
                    "studio.js",
                    "studio.css",
                    "forms.js",
                    "preview.js",
                    "builder.css",
                ):
                    assert asset in page.text
                    assert client.get("/" + asset).is_success
                headers = {"Origin": url, "Authorization": "Bearer " + token}
                assert (
                    client.post("/state", json={}, headers=headers).json()["configs"]
                    == []
                )
                for key in ("Host", "Origin", "Authorization"):
                    assert (
                        client.post(
                            "/state", json={}, headers={**headers, key: "wrong"}
                        ).status_code
                        == 403
                    )
                assert (
                    client.post(
                        "/state", content=b"x" * 2000001, headers=headers
                    ).status_code
                    == 400
                )
        finally:
            server.terminate()
            server.wait(timeout=10)


def test_draft_launch_uses_project_relative_inputs(tmp_path):
    app = Studio(tmp_path)
    content = Path("examples/00-local-chat.yaml").read_text()
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds/00-chat.jsonl").write_bytes(
        Path("examples/seeds/00-chat.jsonl").read_bytes()
    )
    checked = app.check(content, False)
    assert checked["ok"] and ".yaml" not in checked["log"]
    app.request(
        "launch",
        {
            "name": "",
            "content": content,
            "draft": True,
            "run": "draft",
            "resume": False,
        },
    )
    assert app.process.wait(timeout=15) == 0
    assert list(tmp_path.glob("*.yaml")) == []
    assert (tmp_path / "runs/draft/plan.json").exists()
    log = app.request("console", {})
    assert "Final Count" in log["log"]
    assert app.request("console", {"offset": log["offset"]})["log"] == ""
    app.close()


def test_save_rejects_stale_or_invalid_replacements(tmp_path):
    app = Studio(tmp_path)
    content = Path("examples/00-local-chat.yaml").read_text()
    save = {"name": "example.yaml", "content": content}
    app.request("save", save)
    replacement = content.replace("chatml", "jsonl")
    app.request("save", {**save, "content": replacement, "original": content})
    with pytest.raises(ValueError, match="changed"):
        app.request("save", {**save, "original": content})
    with pytest.raises(ValueError):
        app.request(
            "save", {**save, "content": "version: nope", "original": replacement}
        )
    assert (tmp_path / "example.yaml").read_text() == replacement
    app.close()


@pytest.mark.parametrize("shutdown", [False, True])
def test_interruption_and_shutdown_reap_running_job(tmp_path, shutdown):
    app = Studio(tmp_path)
    app.process = subprocess.Popen(
        [sys.executable, "-c", "import time;print('ready',flush=True);time.sleep(60)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert app.process.stdout.readline().strip() == "ready"
        if shutdown:
            app.close()
            assert app.process.returncode is not None
        else:
            app.request("stop", {})
            assert app.process.wait(timeout=10) == -signal.SIGINT
    finally:
        if app.process.poll() is None:
            app.process.kill()
            app.process.wait()
