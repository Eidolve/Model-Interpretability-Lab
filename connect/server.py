"""Entry point for hosts that import this repository as a plugin; needs only the host's Python."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mil.mcp import serve

serve()
