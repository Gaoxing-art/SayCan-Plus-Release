"""Optional explicit time deadline; no historical rental ledger or spending cap."""
import time


def can_start_step(deadline, step_seconds, save_seconds=180, shutdown_seconds=120, now=None):
    now = time.time() if now is None else now
    return now + step_seconds + save_seconds + shutdown_seconds < deadline
