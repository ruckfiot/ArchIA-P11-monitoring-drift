"""Relevé de la configuration matérielle et logicielle (protocole de benchmark)."""
import platform
import subprocess

import numpy as np
import pandas as pd
import psutil
import sklearn


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def describe():
    lscpu = _sh('lscpu')
    field = lambda name: next((l.split(':', 1)[1].strip() for l in lscpu.splitlines() if l.startswith(name + ':')), 'n/a')
    cpu = field('Model name')
    if cpu == 'n/a':
        cpu = platform.processor() or _sh('sysctl -n machdep.cpu.brand_string') or 'n/a'
    return {
        'cpu_model': cpu,
        'architecture': platform.machine(),
        'coeurs_logiques': psutil.cpu_count(logical=True),
        'coeurs_physiques': psutil.cpu_count(logical=False),
        'RAM_Go': round(psutil.virtual_memory().total / 1e9, 2),
        'GPU': _sh('nvidia-smi --query-gpu=name --format=csv,noheader') or 'aucun',
        'OS': platform.platform(),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scikit-learn': sklearn.__version__,
    }
