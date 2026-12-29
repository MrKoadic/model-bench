import argparse
import json
import sys
from pathlib import Path

from .benchmark import Settings, benchmark, render_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark models served by a local Ollama daemon")
    parser.add_argument("models", nargs="+")
    parser.add_argument(
        "--prompt", default="Explain why automated tests are useful in three sentences."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        settings = Settings(
            tuple(args.models),
            args.prompt,
            args.runs,
            args.warmups,
            args.timeout,
            args.endpoint,
            args.allow_remote,
        )
        rows = benchmark(settings)
        report = (
            json.dumps({"schema_version": 1, "results": rows}, indent=2) + "\n"
            if args.format == "json"
            else render_csv(rows)
        )
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stdout.write(report)
        return 1 if any(row["error"] for row in rows) else 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
