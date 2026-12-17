"""Centralized feature and external data-source catalog registry loader & validator."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import ProjectConfig

REQUIRED_INDEX_COLUMNS: tuple[str, ...] = (
    "index_id",
    "index_name",
    "category",
    "classification",
    "implementation_status",
    "mathematical_formula",
    "input_bands_or_variables",
    "sensor_compatibility",
    "native_spatial_resolution",
    "spatial_support_tier",
    "scientific_reference",
    "band_fidelity_status",
    "measurement_class",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Structured descriptor loaded from MASTER_INDEX_CATALOG.csv."""

    feature_id: str
    feature_name: str
    category: str
    formula: str
    required_inputs: str
    source_sensor: str
    native_spatial_resolution: str
    spatial_support_tier: str
    scientific_reference: str
    band_fidelity_status: str
    measurement_class: str
    implementation_status: str


class FeatureRegistry:
    """Runtime view over MASTER_INDEX_CATALOG.csv and EXTERNAL_DATA_SOURCE_CATALOG.csv."""

    def __init__(self, config: ProjectConfig | None = None) -> None:
        self.config = config or ProjectConfig()
        self.index_df = pd.read_csv(self.config.master_index_catalog_path)
        self.sources_df = pd.read_csv(self.config.external_source_catalog_path)
        self._validate()

    def _validate(self) -> None:
        missing = [c for c in REQUIRED_INDEX_COLUMNS if c not in self.index_df.columns]
        if missing:
            raise ValueError(f"MASTER_INDEX_CATALOG.csv missing required columns: {missing}")
        dupes = self.index_df["index_id"][self.index_df["index_id"].duplicated()].tolist()
        if dupes:
            raise ValueError(f"Duplicate feature IDs in MASTER_INDEX_CATALOG.csv: {dupes}")
        src_dupes = self.sources_df["source_id"][self.sources_df["source_id"].duplicated()].tolist()
        if src_dupes:
            raise ValueError(f"Duplicate source IDs in EXTERNAL_DATA_SOURCE_CATALOG.csv: {src_dupes}")

    def list_features(self, *, category: str | None = None, fidelity: str | None = None) -> list[FeatureSpec]:
        """Return typed FeatureSpec entries optionally filtered by category or exact/approx fidelity."""
        df = self.index_df
        if category is not None:
            df = df[df["category"] == category]
        if fidelity is not None:
            df = df[df["band_fidelity_status"] == fidelity]
        return [
            FeatureSpec(
                feature_id=str(row["index_id"]),
                feature_name=str(row["index_name"]),
                category=str(row["category"]),
                formula=str(row["mathematical_formula"]),
                required_inputs=str(row["input_bands_or_variables"]),
                source_sensor=str(row["sensor_compatibility"]),
                native_spatial_resolution=str(row["native_spatial_resolution"]),
                spatial_support_tier=str(row["spatial_support_tier"]),
                scientific_reference=str(row["scientific_reference"]),
                band_fidelity_status=str(row["band_fidelity_status"]),
                measurement_class=str(row["measurement_class"]),
                implementation_status=str(row["implementation_status"]),
            )
            for _, row in df.iterrows()
        ]

    def summary_counts(self) -> dict[str, int]:
        """Return compact counts of registered features and sources."""
        return {
            "total_features": int(len(self.index_df)),
            "total_sources": int(len(self.sources_df)),
            "exact_fidelity": int((self.index_df["band_fidelity_status"] == "Exact").sum()),
            "approx_fidelity": int((self.index_df["band_fidelity_status"] != "Exact").sum()),
        }
