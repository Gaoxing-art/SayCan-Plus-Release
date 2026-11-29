"""Publish CPU preparation products only after all files have been written."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import tempfile


@contextmanager
def staged_directory(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode stable: unlinking it can let competing writers diverge.
    with (output.parent / ('.' + output.name + '.prepare.lock')).open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists() or output.is_symlink():
            raise FileExistsError('Prepared output already exists: ' + str(output))
        stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.preparing-', dir=output.parent))
        try:
            yield stage
            if output.exists() or output.is_symlink():
                raise FileExistsError('Output appeared during preparation: ' + str(output))
            stage.rename(output)
        except BaseException:
            # Preserve partial files for diagnosis without blocking the next run.
            if stage.exists():
                stage.rename(stage.with_name(stage.name.replace('.preparing-', '.failed-', 1)))
            raise
