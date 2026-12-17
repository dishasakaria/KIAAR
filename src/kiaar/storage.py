"""Partitioned Parquet storage engine enforcing non-destructive layer separation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .config import ProjectConfig, StorageLayer


def _ensure_safe_target(target_dir: Path, layer_dir: Path, config: ProjectConfig) -> None:
    """Enforce containment inside the requested lake layer and block protected dirs."""
    resolved = target_dir.resolve()
    layer_resolved = layer_dir.resolve()
    try:
        resolved.relative_to(layer_resolved)
    except ValueError as exc:
        raise PermissionError(f"Path traversal outside storage layer {layer_resolved} is forbidden: {resolved}") from exc

    protected = [
        (config.root_dir / "data" / "processed").resolve(),
        (config.root_dir / "KIAAR_Cleaned_Farm_Boundaries").resolve(),
        (config.root_dir / "new-2020 - Copy").resolve(),
    ]
    for p_dir in protected:
        if resolved == p_dir or p_dir in resolved.parents:
            raise PermissionError(f"Refusing to write inside protected existing dataset directory: {resolved}")


def write_partitioned_parquet(
    df: pd.DataFrame,
    *,
    layer: StorageLayer | str,
    dataset_name: str,
    partition_cols: Iterable[str] = ("source_id", "year"),
    config: ProjectConfig | None = None,
    overwrite_partitions: bool = False,
) -> Path:
    """Write a DataFrame to a partitioned Parquet dataset using PyArrow."""
    cfg = config or ProjectConfig()
    layer_dir = cfg.layer_path(layer)
    out_dir = layer_dir / dataset_name
    _ensure_safe_target(out_dir, layer_dir, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    if "year" in partition_cols and "year" not in work.columns:
        if "acquisition_date" in work.columns:
            work["year"] = pd.to_datetime(work["acquisition_date"]).dt.year.astype("int32")
        elif "date" in work.columns:
            work["year"] = pd.to_datetime(work["date"]).dt.year.astype("int32")
        else:
            work["year"] = 0

    part_list = [col for col in partition_cols if col in work.columns]
    table = pa.Table.from_pandas(work, preserve_index=False)
    behavior = "overwrite_or_ignore" if overwrite_partitions else "error"
    pq.write_to_dataset(
        table,
        root_path=str(out_dir),
        partition_cols=part_list or None,
        existing_data_behavior=behavior,
    )
    return out_dir


def read_partitioned_parquet(
    *,
    layer: StorageLayer | str,
    dataset_name: str,
    filters: ds.Expression | None = None,
    columns: list[str] | None = None,
    config: ProjectConfig | None = None,
) -> pd.DataFrame:
    """Read a partitioned Parquet dataset with optional predicate pushdown."""
    cfg = config or ProjectConfig()
    target = cfg.layer_path(layer) / dataset_name
    if not target.exists():
        raise FileNotFoundError(f"Parquet dataset not found: {target}")
    dataset = ds.dataset(str(target), format="parquet", partitioning="hive")
    return dataset.to_table(columns=columns, filter=filters).to_pandas()
