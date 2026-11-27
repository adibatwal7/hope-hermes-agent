"""Hermes cron wrapper for the Prior-Art Radar (no-agent script mode).

Schedule: `0 14 * * 1` (Mondays, 9 AM New York in winter / 10 AM in summer).
Uses the semantic-search venv if it exists, otherwise plain python3
(keyword search). Copy to /opt/data/scripts/.
"""
import os
import subprocess
import sys
from pathlib import Path

SKILL = Path(os.environ.get("RADAR_DIR", "/opt/data/skills/research/prior-art-radar"))
VENV_PY = Path(os.environ.get("HOPE_RAG_PYTHON", "/opt/data/venvs/hope-rag/bin/python"))
python = str(VENV_PY) if VENV_PY.exists() else sys.executable

result = subprocess.run([python, str(SKILL / "scripts" / "radar.py")],
                        cwd=SKILL, text=True, capture_output=True, timeout=900)
if result.returncode:
    print(f"Prior-art radar failed: {(result.stderr or result.stdout).strip()[-800:]}")
    sys.exit(result.returncode)
print(result.stdout.strip() or "Prior-art radar failed: no report returned.")
