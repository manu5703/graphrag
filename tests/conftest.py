import sys
from pathlib import Path

# Make the root-level scripts importable from tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
