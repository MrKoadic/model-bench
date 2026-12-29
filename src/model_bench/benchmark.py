import csv
import io
import ipaddress
import math
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx


@dataclass(frozen=True)
class Settings:
    models: tuple[str, ...]
    prompt: str
    runs: int = 3
    warmups: int = 1
    timeout: float = 120.0
    endpoint: str = "http://127.0.0.1:11434"
    allow_remote: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.models, tuple)
            or not self.models
            or any(not isinstance(model, str) or not model.strip() for model in self.models)
        ):
            raise ValueError("Provide at least one nonempty model name")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Prompt must not be empty")
        if (
            type(self.runs) is not int
            or type(self.warmups) is not int
            or not 1 <= self.runs <= 10000
            or not 0 <= self.warmups <= 100
        ):
            raise ValueError("Runs must be 1..10000 and warmups 0..100")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Timeout must be finite and positive")
        validate_endpoint(self.endpoint, self.allow_remote)


def validate_endpoint(endpoint: str, allow_remote: bool = False) -> str:
    if not isinstance(endpoint, str):
        raise ValueError("Endpoint must be a string")
    if not isinstance(allow_remote, bool):
        raise ValueError("allow_remote must be a boolean")
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid endpoint") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or port == 0
    ):
        raise ValueError("Endpoint must be an HTTP origin without credentials or a path")
    host = parsed.hostname.lower()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback and not allow_remote:
        raise ValueError("Remote endpoints require --allow-remote")
    return endpoint.rstrip("/")


def _measurement(client: httpx.Client, settings: Settings, model: str, run: int) -> dict:
    started = time.perf_counter()
    base = {"model": model, "run": run}
    try:
        response = client.post(
            f"{validate_endpoint(settings.endpoint, settings.allow_remote)}/api/generate",
            json={
                "model": model,
                "prompt": settings.prompt,
                "stream": False,
                "options": {"temperature": 0, "seed": 0},
            },
            timeout=settings.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("done") is not True:
            raise ValueError("Invalid response")
        fields = ("eval_count", "eval_duration", "prompt_eval_count", "total_duration")
        for field in fields:
            value = data.get(field)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError("Invalid metric")
        count, duration = data.get("eval_count"), data.get("eval_duration")
        return base | {
            "wall_seconds": time.perf_counter() - started,
            "output_tokens": count,
            "prompt_tokens": data.get("prompt_eval_count"),
            "generation_seconds": duration / 1e9 if duration is not None else None,
            "total_seconds": data["total_duration"] / 1e9
            if data.get("total_duration") is not None
            else None,
            "tokens_per_second": count / (duration / 1e9)
            if count is not None and duration
            else None,
            "error": None,
        }
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code}"
    except httpx.TimeoutException:
        error = "Request timed out"
    except httpx.HTTPError:
        error = "Connection failed"
    except (ValueError, TypeError):
        error = "Invalid Ollama response"
    return base | {
        "wall_seconds": time.perf_counter() - started,
        "output_tokens": None,
        "prompt_tokens": None,
        "generation_seconds": None,
        "total_seconds": None,
        "tokens_per_second": None,
        "error": error,
    }


def benchmark(settings: Settings, client: httpx.Client | None = None) -> tuple[dict, ...]:
    if client is None:
        with httpx.Client(follow_redirects=False, trust_env=False) as owned:
            return benchmark(settings, owned)
    results = ()
    for model in settings.models:
        for warmup in range(settings.warmups):
            row = _measurement(client, settings, model, 0)
            if row["error"]:
                results = (*results, row | {"phase": "warmup"})
                break
        else:
            results = (
                *results,
                *(
                    _measurement(client, settings, model, run + 1) | {"phase": "measured"}
                    for run in range(settings.runs)
                ),
            )
    return tuple(results)


def render_csv(rows: tuple[dict, ...]) -> str:
    output = io.StringIO(newline="")
    fields = (
        "model",
        "run",
        "phase",
        "wall_seconds",
        "output_tokens",
        "prompt_tokens",
        "generation_seconds",
        "total_seconds",
        "tokens_per_second",
        "error",
    )
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
