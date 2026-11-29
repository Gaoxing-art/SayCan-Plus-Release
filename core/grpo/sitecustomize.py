"""Explicit Ray worker startup hook; inactive during normal Python/CPU use."""
import os
import sys
from pathlib import Path

if os.environ.get('SAYCAN_GRPO_AUTO') == '1':
    command = ' '.join(getattr(sys, 'orig_argv', sys.argv))
    if 'setup_worker.py' not in command and any(s in command for s in ('default_worker.py', 'multiprocessing.spawn')):
        try:
            root = os.environ.get('SAYCAN_GRPO_KERNEL_CACHE')
            if root:
                worker_cache = Path(root) / str(os.getpid())
                for name, folder in [('TRITON_CACHE_DIR', 'triton'), ('TORCH_EXTENSIONS_DIR', 'extensions'),
                                     ('TORCHINDUCTOR_CACHE_DIR', 'inductor')]:
                    os.environ[name] = str(worker_cache / folder)
            from core.grpo.bootstrap import install
            install()
        except Exception:
            import traceback
            traceback.print_exc()
            os._exit(71)
