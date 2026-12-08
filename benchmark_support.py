from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd


def fixed_support_indices(task_path, shots, available):
    """Use the benchmark's saved support order, or a seed independent of the model."""
    task_path = Path(task_path)
    if available == 0:
        raise ValueError(f"{task_path}: the support partition is empty")
    size = min(shots, available)
    path = task_path / f"fixed_val_support_{shots}shots.csv"
    if path.is_file():
        indices = pd.read_csv(path)["support_idx"]
        if len(indices) != size:
            raise ValueError(f"{path}: expected {size} support indices, found {len(indices)}")
        return _validated_indices(indices, path, available)
    random = np.random.default_rng(crc32(task_path.name.encode("utf-8")))
    return random.choice(available, size=size, replace=False)


def fixed_query_indices(task_path, shots, queries, available):
    task_path = Path(task_path)
    size = min(queries, available)
    # Older trainers named the query file after the support budget.
    for budget in dict.fromkeys((queries, shots)):
        path = task_path / f"fixed_val_query_{budget}shots.csv"
        if path.is_file():
            indices = pd.read_csv(path)["query_idx"]
            if len(indices) == size:
                return _validated_indices(indices, path, available)
    random = np.random.default_rng(crc32(f"{task_path.name}/query".encode("utf-8")))
    return random.choice(available, size=size, replace=False)


def _validated_indices(indices, path, available):
    values = indices.to_numpy(copy=True)
    if not len(values):
        return np.empty(0, dtype=np.intp)
    if (not np.issubdtype(values.dtype, np.integer) or np.any(values < 0)
            or np.any(values >= available) or len(np.unique(values)) != len(values)):
        raise ValueError(f"{path}: invalid indices for {available} rows")
    return values
