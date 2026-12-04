# Contributing

```bash
git clone https://github.com/basaanithanaveenkumar/HALE-WAM.git
cd HALE-WAM
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

- Follow [`CLAUDE.md`](CLAUDE.md): one class per file, docstrings, short step-by-step comments, loguru for logging.
- Format and lint with `black .` and `ruff check .`.
- Smoke-test a change with `hale-wam-train --config configs/overfit.yaml`.
- The test suite is on the `backup/rl-and-tests` branch.
