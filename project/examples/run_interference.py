"""Minimal programmatic example.

For a CLI version with rich output, see `errornodebench interference --help`.

Usage:
    cp .env.example .env
    python examples/run_interference.py
"""

from __future__ import annotations

from dotenv import load_dotenv

from errornodebench.runner import ModelConfig, run_interference


def main() -> None:
    load_dotenv()
    models = ModelConfig(
        solver="gpt-5.5",
        consolidator="gpt-5.5",
        judge="gpt-5.5",
    )
    result = run_interference(models=models, seeds=1, progress=print)
    print()
    print(result.summary())


if __name__ == "__main__":
    main()
