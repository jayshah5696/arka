"""Loopback workspace for trusted local Arka projects."""

import codecs
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import click
import polars as pl

from arka.core.paths import identifier
from arka.studio_preview import preview

CLI = [sys.executable, "-u", "-c", "from arka import main; main()", "--config", "-"]


def clean_log(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class Studio:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.process = None
        self.log = tempfile.TemporaryFile()
        self.run_id = None
        self.generation = 0
        self.control = Lock()
        self.preview_lock = Lock()
        self.closed = False

    def close(self):
        with self.control:
            self.closed = True
            if self.process and self.process.poll() is None:
                self.process.send_signal(signal.SIGINT)
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.log.close()

    def local(self, *parts):
        path = self.root.joinpath(*parts)
        if path.resolve() != path:
            raise ValueError("Use files within the project without symlinks")
        return path

    def config(self, name):
        if Path(identifier(name)).suffix not in {".yaml", ".yml"}:
            raise ValueError("Choose a YAML filename")
        return self.local(name)

    def save(self, name, content, original=None):
        path = self.config(name)
        if original is None:
            with open(
                path,
                "x",
                encoding="utf8",
                opener=lambda p, flags: os.open(p, flags, 0o600),
            ) as out:
                out.write(content)
            return
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            tmp = Path(folder) / "draft"
            tmp.write_text(content, encoding="utf8")
            if path.read_text() != original:
                raise ValueError("Config changed on disk. Reopen it or save a copy.")
            tmp.chmod(path.stat().st_mode & 0o777)
            os.replace(tmp, path)

    def records(self, run, stage, kind, reason, query, offset):
        if kind not in ("data", "dropped") or not isinstance(offset, int) or offset < 0:
            raise ValueError("Invalid record selection")
        path = self.local(
            "runs", identifier(run), "stages", identifier(stage), kind + ".parquet"
        )
        if not path.exists():
            return {"rows": [], "total": 0, "missing": True}
        rows = pl.scan_parquet(path, glob=False)
        if reason and kind == "dropped":
            rows = rows.filter(pl.col("drop_reason") == reason)
        if query:
            rows = rows.filter(
                pl.any_horizontal(
                    pl.col(c)
                    .str.to_lowercase()
                    .str.contains(query.lower(), literal=True)
                    for c in ["id", "payload_json"]
                )
            )
        return {
            "total": rows.select(pl.len()).collect().item(),
            "rows": rows.slice(offset, 25).collect().to_dicts(),
        }

    def state(self):
        runs = []
        warnings = []
        for path in self.local("runs").glob("*/report/run_report.json"):
            try:
                run = identifier(path.parents[1].name)
                report = json.loads(
                    self.local("runs", run, "report", path.name).read_text()
                )
                if not isinstance(report, dict) or report.get("run_id") != run:
                    raise ValueError("Run ID mismatch")
                if not isinstance(report.get("stage_yields"), list) or not all(
                    isinstance(s, dict)
                    and isinstance(s.get("stage"), str)
                    and all(
                        isinstance(s.get(k), int)
                        for k in ("count_in", "count_out", "dropped_count")
                    )
                    for s in report["stage_yields"]
                ):
                    raise ValueError("Invalid stage counts")
                runs.append(report)
            except (OSError, ValueError) as exc:
                warnings.append(f"{path}: {exc}")
        configs = []
        for path in self.root.iterdir():
            if path.suffix not in (".yaml", ".yml") or path.is_symlink():
                continue
            try:
                config = self.config(path.name)
            except ValueError:
                continue
            if config.is_file():
                configs.append(path.name)
        return {
            "root": str(self.root),
            "configs": sorted(configs),
            "runs": sorted(runs, key=lambda r: str(r.get("timestamp")), reverse=True),
            "warnings": warnings,
            **self.console(),
        }

    def console(self, offset=None, generation=None):
        if generation is not None and generation != self.generation:
            raise ValueError("Another run started. Reopen Console.")
        code = self.process.poll() if self.process else None
        size = os.fstat(self.log.fileno()).st_size
        if offset is None:
            offset = max(0, size - 65536)
        if not isinstance(offset, int) or not 0 <= offset <= size:
            raise ValueError("Invalid console offset")
        log = os.pread(self.log.fileno(), min(size - offset, 65536), offset)
        text, consumed = codecs.utf_8_decode(
            log, "replace", code is not None and offset + len(log) == size
        )
        return {
            "active": self.run_id,
            "generation": self.generation,
            "code": code,
            "offset": offset + consumed,
            "more": offset + len(log) < size,
            "log": clean_log(text),
        }

    def check(self, content, preview):
        result = subprocess.run(
            [*CLI, "--dry-run" if preview else "--validate-config"],
            cwd=self.root,
            input=content,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        return {"ok": result.returncode == 0, "log": clean_log(result.stdout)}

    def launch(self, name, run, resume, content=None):
        if self.closed:
            raise ValueError("Workspace is closing")
        if self.process and self.process.poll() is None:
            raise ValueError("A run is already active")
        if self.local("runs", identifier(run)).exists() != resume:
            raise ValueError("Choose a new run ID or resume an existing run")
        args = [*CLI, "--run-id", run]
        if resume:
            args.append("--resume")
        # Supply a fixed snapshot without creating a second project config or
        # sending credentials in the command line. The CLI records its usual plan.
        with tempfile.TemporaryFile(mode="w+", encoding="utf8") as snapshot:
            snapshot.write(
                self.config(name).read_text() if content is None else content
            )
            snapshot.seek(0)
            self.log.seek(0)
            self.log.truncate()
            self.process = subprocess.Popen(
                args,
                cwd=self.root,
                stdin=snapshot,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.run_id = run
        self.generation += 1

    def request(self, action, data):
        match action:
            case "preview":
                run = identifier(data["run"])
                source = identifier(data["source"])
                if not self.preview_lock.acquire(blocking=False):
                    raise ValueError("Another preview is running. Retry shortly.")
                try:
                    return preview(
                        self.local("runs", run, "stages", source, "data.parquet"),
                        self.local("runs", run, "plan.json"),
                        source,
                        data["stage"],
                        data["config"],
                        upstream=data.get("upstream"),
                        root=self.root,
                    )
                finally:
                    self.preview_lock.release()
            case "compare":
                from arka.studio_compare import compare_runs

                return compare_runs(self.local, **data)
            case "builder":
                from arka.studio_builder import builder

                return builder(data["content"])
            case "yaml":
                from arka.studio_builder import serialize

                return serialize(**data)
            case "console":
                with self.control:
                    return self.console(**data)
            case "state":
                with self.control:
                    return self.state()
            case "settings":
                path = self.local("runs", identifier(data["run"]), "plan.json")
                return (
                    json.loads(path.read_text())["settings"] if path.exists() else None
                )
            case "read":
                return self.config(data["name"]).read_text()
            case "save":
                from arka.studio_builder import validate_editor

                validate_editor(data["content"])
                with self.control:
                    return self.save(**data)
            case "check":
                return self.check(**data)
            case "launch":
                with self.control:
                    if (
                        not data.get("draft")
                        and self.config(data["name"]).read_text() != data["content"]
                    ):
                        raise ValueError(
                            "Config changed on disk. Reopen before launching."
                        )
                    return self.launch(
                        data["name"], data["run"], data["resume"], data["content"]
                    )
            case "records":
                return self.records(**data)
            case "stop":
                with self.control:
                    if data.get("generation", self.generation) != self.generation:
                        raise ValueError("Another run started. Reopen Console.")
                    if self.process and self.process.poll() is None:
                        self.process.send_signal(signal.SIGINT)
                        return None
        raise ValueError("Unknown action or inactive run")


@click.command()
@click.option(
    "--project",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=".",
    show_default=True,
)
@click.option("--port", type=click.IntRange(0, 65535), default=0)
@click.option("--no-open", is_flag=True)
def view(project, port, no_open):
    """Browse runs and execute trusted configs in PROJECT."""
    app = Studio(project)
    token = secrets.token_urlsafe()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assets = {
                "/": ("studio.html", "text/html"),
                "/studio.js": ("studio.js", "text/javascript"),
                "/builder.js": ("builder.js", "text/javascript"),
                "/forms.js": ("forms.js", "text/javascript"),
                "/preview.js": ("preview.js", "text/javascript"),
                "/builder.css": ("builder.css", "text/css"),
                "/studio.css": ("studio.css", "text/css"),
            }
            if self.path not in assets or self.headers.get("Host") != host:
                return self.send_error(404)
            file, mime = assets[self.path]
            self.reply(Path(__file__).with_name(file).read_bytes(), mime)

        def do_POST(self):
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Authorization") != "Bearer " + token
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                result = app.request(self.path[1:], data)
                self.reply(
                    json.dumps(result, allow_nan=False).encode(), "application/json"
                )
            except (
                ValueError,
                OSError,
                TypeError,
                KeyError,
                subprocess.TimeoutExpired,
                pl.exceptions.PolarsError,
            ) as exc:
                self.reply(json.dumps(str(exc)).encode(), "application/json", 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        url = f"http://{host}/#{token}"
        click.echo(url)
        if not no_open:
            webbrowser.open(url)
        old = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, old)
            app.close()
