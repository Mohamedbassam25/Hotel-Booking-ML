"""Project entry point.

Thin wrapper: all of the work lives in src/inference/cli.py so that this file
stays small and a teammate editing it cannot break the application.

    python main.py analyze
    python main.py cluster
    python main.py predict --task segment
    python main.py app

The same commands run as `python -m src.inference.cli ...`.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
