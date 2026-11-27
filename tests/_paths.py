"""Put every module folder on sys.path once, for all test files."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT / "eval", ROOT / "hope-mini",
          ROOT / "skills" / "job-discovery" / "scripts",
          ROOT / "skills" / "prior-art-radar" / "scripts",
          ROOT / "skills" / "memory" / "scripts"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
