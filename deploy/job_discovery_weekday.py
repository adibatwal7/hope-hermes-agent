"""Hermes cron wrapper: deliver job discovery once at 08:30 New York time on weekdays.

Schedule it at BOTH possible UTC times: `30 12,13 * * 1-5`. Only the run that
lands on 08:30 in New York does anything, so it survives daylight-saving
changes. (A single `30 12 * * *` schedule silently goes quiet every winter.)
It checks only the hour, so a run that starts a minute or two late still sends.

Lives in /opt/data/scripts/ on the server; copied here for reference.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import subprocess
import sys

now = datetime.now(ZoneInfo("America/New_York"))
if now.weekday() < 5 and now.hour == 8:
    skill_dir = Path("/opt/data/skills/productivity/job-discovery")
    result = subprocess.run(
        [sys.executable, str(skill_dir / "scripts" / "discover.py")],
        cwd=skill_dir, text=True, capture_output=True, timeout=150,
    )
    if result.returncode:
        print(f"Job discovery failed: {(result.stderr or result.stdout).strip()[:800]}")
        sys.exit(result.returncode)

    lines = result.stdout.splitlines()
    body = "\n".join(lines[1:]).strip()  # drop the fetched/new diagnostic line
    if not body:
        print("Job discovery failed: no report returned.")
        sys.exit(1)
    if body.startswith("No new matching roles today."):
        parts = body.splitlines()
        errors = [line.removeprefix("⚠ ") for line in parts if line.startswith("⚠ ")]
        print("No new matching roles today." + (" Boards that failed: " + "; ".join(errors) if errors else ""))
    else:
        print(body.replace("\n⚠ ", "\nBoards that failed: "))
