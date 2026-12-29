import csv
import io
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from model_bench.benchmark import Settings, benchmark, render_csv, validate_endpoint
from model_bench.cli import main


def test_endpoint_policy():
    assert validate_endpoint("http://localhost:11434/") == "http://localhost:11434"
    assert validate_endpoint("http://127.0.0.1:11434")
    assert validate_endpoint("http://[::1]:11434")
    with pytest.raises(ValueError):
        validate_endpoint("https://example.com")
    assert validate_endpoint("https://example.com", True)
    for value in ("file:///tmp/x", "http://user:pass@localhost", "http://localhost/x"):
        with pytest.raises(ValueError):
            validate_endpoint(value, True)


def test_settings_validation():
    for values in (
        {"runs": 0},
        {"warmups": -1},
        {"timeout": 0},
        {"prompt": ""},
        {"models": ()},
        {"timeout": float("nan")},
        {"runs": 10001},
    ):
        with pytest.raises(ValueError):
            Settings(**({"models": ("tiny",), "prompt": "hi"} | values))


def test_metrics_and_warmups():
    calls = []

    def reply(request):
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "done": True,
                "eval_count": 20,
                "eval_duration": 2_000_000_000,
                "prompt_eval_count": 5,
                "total_duration": 3_000_000_000,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        rows = benchmark(Settings(("tiny",), "hello", runs=2, warmups=1), client)
    assert len(calls) == 3
    assert len(rows) == 2
    assert rows[0]["tokens_per_second"] == 10
    assert rows[0]["wall_seconds"] >= 0
    assert calls[0]["stream"] is False
    assert "prompt" not in rows[0]
    parsed = list(csv.DictReader(io.StringIO(render_csv(rows))))
    assert parsed[0]["model"] == "tiny"


def test_errors_and_missing_metrics():
    def reply(request):
        if json.loads(request.content)["model"] == "missing":
            return httpx.Response(404, json={"error": "secret prompt"})
        return httpx.Response(200, json={"done": True})

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        rows = benchmark(Settings(("missing", "tiny"), "private", runs=1, warmups=0), client)
    assert rows[0]["error"] == "HTTP 404"
    assert rows[1]["tokens_per_second"] is None
    assert "secret" not in json.dumps(rows)


def test_protocol_and_transport_errors():
    for response in ({"done": False}, {"done": True, "eval_count": -1}, []):
        with httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))
        ) as client:
            row = benchmark(Settings(("tiny",), "hi", runs=1, warmups=0), client)[0]
        assert row["error"] == "Invalid Ollama response"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("private"))
        )
    ) as client:
        row = benchmark(Settings(("tiny",), "hi", runs=1, warmups=0), client)[0]
    assert row["error"] == "Connection failed"


def test_main_validation(capsys):
    assert main(["tiny", "--runs", "0"]) == 2
    assert "Error:" in capsys.readouterr().err


def test_cli_integration():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps(
                {"done": True, "eval_count": 4, "eval_duration": 1_000_000_000}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "model_bench",
                "tiny",
                "--runs",
                "1",
                "--warmups",
                "0",
                "--endpoint",
                f"http://127.0.0.1:{server.server_port}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["results"][0]["tokens_per_second"] == 4
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_library_type_validation():
    for values in (
        {"models": ["tiny"]},
        {"models": (3,)},
        {"runs": 1.5},
        {"warmups": True},
        {"timeout": "10"},
        {"prompt": 3},
    ):
        with pytest.raises(ValueError):
            Settings(**({"models": ("tiny",), "prompt": "hi"} | values))


def test_warmup_failure():
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500))) as client:
        rows = benchmark(Settings(("tiny",), "hi", runs=2, warmups=1), client)
    assert len(rows) == 1
    assert rows[0]["phase"] == "warmup"


def test_timeout():
    def timeout(request):
        raise httpx.ReadTimeout("private")

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        rows = benchmark(Settings(("tiny",), "hi", runs=1, warmups=0), client)
    assert rows[0]["error"] == "Request timed out"


def test_cli_file_output(tmp_path):
    from unittest.mock import patch

    destination = tmp_path / "report.csv"
    with patch("model_bench.cli.benchmark", return_value=()):
        assert main(["tiny", "--format", "csv", "--output", str(destination)]) == 0
    assert destination.read_text().startswith("model,run,phase,")


def test_endpoint_and_permission_types():
    for endpoint in (123, None, b"http://127.0.0.1:11434"):
        with pytest.raises(ValueError, match="Endpoint must be a string"):
            validate_endpoint(endpoint)
        with pytest.raises(ValueError, match="Endpoint must be a string"):
            Settings(("tiny",), "hi", endpoint=endpoint)
    for allow_remote in ("false", "true", 0, 1, None):
        with pytest.raises(ValueError, match="allow_remote must be a boolean"):
            validate_endpoint("https://example.com", allow_remote)
        with pytest.raises(ValueError, match="allow_remote must be a boolean"):
            Settings(("tiny",), "hi", endpoint="https://example.com", allow_remote=allow_remote)
