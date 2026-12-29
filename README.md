model-bench
===========

Benchmark models already installed in Ollama, using sequential, repeatable generation requests. Export individual measurements as JSON or CSV without saving prompts or generated text in reports.

Requirements
------------

Python 3.11 or newer and a running Ollama server with the requested models installed. This tool does not download models, run model files, or evaluate response quality.

Installation
------------

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
model-bench --help
```

Usage
-----

```sh
model-bench llama3.2:3b --runs 5 --warmups 1
model-bench llama3.2:3b qwen2.5:3b --prompt 'Explain database indexes.' --format csv --output results.csv
model-bench llama3.2:3b --endpoint http://127.0.0.1:11434 --timeout 180 --output results.json
```

The default is three measured requests after one discarded warmup per model. Temperature and seed are both zero. Models run sequentially, so the results do not describe concurrent serving performance. A failed warmup produces one error record and skips measured requests for that model. A failed measured request produces an error record and the remaining runs continue.

Reports include wall-clock request latency, server generation and total duration, input/output token counts, and generation tokens per second. Duration fields supplied by Ollama are converted from nanoseconds to seconds. Missing server metrics remain null rather than being estimated. Wall time includes HTTP and JSON processing; generation throughput uses only Ollama's evaluation duration. CSV null values are empty fields. Report schema version 1 is included in JSON.

The default prompt is a short explanation of automated tests. Pass the same explicit prompt for comparisons. Record hardware, Ollama version, model digest, quantization, power settings, and other running workloads alongside results. These details are not automatically collected. Warmups reduce loading effects but do not guarantee thermal or cache consistency.

Privacy and endpoints
---------------------

Requests go to `http://127.0.0.1:11434` by default. Only literal loopback IP addresses and the hostname `localhost` are accepted unless `--allow-remote` is set. Endpoints must be HTTP origins without credentials, paths, query strings, or fragments. Redirects and environment proxy settings are disabled. Keep local hostname resolution trustworthy.

```sh
model-bench llama3.2:3b --endpoint https://models.example.com --allow-remote
```

Remote mode sends your prompt to that server. Use it only with a server you trust. Server error bodies and generated text are omitted from reports. Prompt arguments can still appear in shell history and process listings. The timeout is an HTTP timeout for network operations, not a hard deadline for an entire benchmark. Exit codes: 0 for successful measurements, 1 for any request failure, 2 for invalid configuration or output errors, and 130 for interruption.

Development
-----------

```sh
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
python -m build
```

Tests use an isolated HTTP server and mocked Ollama responses. They do not prove performance on a real model or machine. Coverage must remain at least 80%.

License
-------

MIT. See LICENSE. Contribution guidelines, security reporting, and community standards are in CONTRIBUTING.md, SECURITY.md, and CODE_OF_CONDUCT.md.
