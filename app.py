#!/usr/bin/env python
"""Start the local web app:  python app.py   (add --smoke to use the synthetic demo model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from fairprice.app.server import main  # noqa: E402

if __name__ == "__main__":
    main()
