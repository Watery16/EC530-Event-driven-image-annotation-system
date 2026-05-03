"""Sanity checks for Redis, MongoDB, and FAISS dependencies and connectivity.

This is a thin wrapper around ``image_system.cli check-backends`` that you
can run as a script. It exits non-zero on any failure so it is CI-friendly.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from image_system.cli import main as cli_main  # noqa: E402


def main() -> int:
    return cli_main(["check-backends"])


if __name__ == "__main__":
    raise SystemExit(main())
