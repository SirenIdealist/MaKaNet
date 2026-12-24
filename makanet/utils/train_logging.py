"""Small training helpers: tee logging, deterministic seeding, best-metric extraction."""

from __future__ import annotations

import random
import sys

import numpy as np
import torch

__all__ = ['TeeLogger', 'set_all_seeds', 'extract_best_metrics']


class TeeLogger:
    """Duplicate stdout/stderr to a log file while still printing to the terminal."""

    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def set_all_seeds(seed=0, deterministic=True):
    """Seed python, numpy, torch and (optionally) CUDA for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def extract_best_metrics(results_csv):
    """Return ``{metric_key: max_value}`` for every ``metrics/*`` column of a results.csv."""
    import pandas as pd

    df = pd.read_csv(results_csv)
    cols = [c for c in df.columns if str(c).strip().startswith('metrics/')]
    return {c.strip(): float(df[c].max()) for c in cols}
