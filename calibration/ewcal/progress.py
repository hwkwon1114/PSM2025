"""Low-cost, flushed progress messages and child-process status."""
from pathlib import Path
import time


def message(stage, text):
    print(f'[{time.strftime("%H:%M:%S")}] {stage}: {text}', flush=True)


def latest_status(folder):
    log_path = Path(folder) / 'solver.log'
    if not log_path.is_file():
        return 'waiting for solver output.'
    with log_path.open('rb') as f:
        f.seek(max(0, log_path.stat().st_size - 2048))
        lines = f.read().decode(errors='replace').splitlines()
    rows = [line.strip() for line in lines if line.strip()]
    age = max(0.0, time.time() - log_path.stat().st_mtime)
    if not rows:
        return 'solver log is empty.'
    return f'{rows[-1][:200]} (updated {age:.0f}s ago)'
