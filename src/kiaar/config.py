"""Central configuration, storage-tier routing, and secret-safe credential checks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class StorageLayer(StrEnum):
    """Logical separation of immutable extraction stores vs derived datasets."""

    RAW_OBSERVATIONS = "raw_observations"
    DERIVED_INDICES = "derived_indices"
    TEMPORAL_FEATURES = "temporal_features"
    REGIONAL_CLIMATE = "regional_climate"
    FARM_OBSERVATIONS = "farm_observations"
    MODELING_READY = "modeling_ready"


@dataclass(frozen=True)
class CredentialStatus:
    """Boolean-only summary of available authentication without exposing secrets."""

    gee_project: str
    gee_adc_present: bool
    earthdata_netrc_present: bool
    earthdata_env_present: bool
    bhoonidhi_env_present: bool
    cds_rc_present: bool


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable workspace paths, CRS defaults, and lake layer locations."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    gee_project: str = field(
        default_factory=lambda: os.environ.get("KIAAR_GEE_PROJECT", "utopian-bonito-467617-p4")
    )
    metric_crs: str = "EPSG:32643"
    geographic_crs: str = "EPSG:4326"
    interior_buffer_m: float = -5.0
    study_bbox_wgs84: tuple[float, float, float, float] = (
        75.048,
        16.357,
        75.182,
        16.400,
    )

    @property
    def plots_gpkg_path(self) -> Path:
        return self.root_dir / "data" / "processed" / "plots_master.gpkg"

    @property
    def plots_geojson_path(self) -> Path:
        return self.root_dir / "data" / "processed" / "plots_master.geojson"

    @property
    def master_index_catalog_path(self) -> Path:
        return self.root_dir / "docs" / "research" / "MASTER_INDEX_CATALOG.csv"

    @property
    def external_source_catalog_path(self) -> Path:
        return self.root_dir / "docs" / "research" / "EXTERNAL_DATA_SOURCE_CATALOG.csv"

    @property
    def lake_root(self) -> Path:
        return self.root_dir / "data" / "lake"

    def layer_path(self, layer: StorageLayer | str) -> Path:
        """Return the directory for a partitioned Parquet storage layer."""
        resolved = StorageLayer(layer)
        return self.lake_root / resolved.value

    def check_credentials(self) -> CredentialStatus:
        """Inspect credential presence on disk or environment without printing values."""
        home = Path.home()
        gee_adc = (home / ".config" / "earthengine" / "credentials").exists()
        netrc = (home / ".netrc").exists() or (home / "_netrc").exists()
        ed_env = bool(
            os.environ.get("EARTHDATA_TOKEN")
            or (os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD"))
        )
        bh_env = bool(
            os.environ.get("BHOONIDHI_USER") and os.environ.get("BHOONIDHI_PASSWORD")
        )
        cds_rc = (home / ".cdsapirc").exists()
        return CredentialStatus(
            gee_project=self.gee_project,
            gee_adc_present=gee_adc,
            earthdata_netrc_present=netrc,
            earthdata_env_present=ed_env,
            bhoonidhi_env_present=bh_env,
            cds_rc_present=cds_rc,
        )


def get_config(root_dir: Path | str | None = None) -> ProjectConfig:
    """Construct a ProjectConfig anchored optionally to a custom workspace root."""
    if root_dir is None:
        return ProjectConfig()
    return ProjectConfig(root_dir=Path(root_dir).resolve())
