"""Regenerate the synthetic sample data in data/ (seeded, deterministic)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cashflow.data_gen import generate  # noqa: E402

if __name__ == "__main__":
    frames = generate(ROOT / "data")
    for k, v in frames.items():
        print(f"{k:16s} {len(v):5d} rows")
