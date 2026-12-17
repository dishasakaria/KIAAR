"""Verification tests for the KIAAR consolidated extraction foundation (Step 1)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kiaar import ProjectConfig, StorageLayer, get_config  # noqa: E402
from kiaar.ee_client import gdf_to_ee_feature_collection, initialize_ee, iter_date_windows  # noqa: E402
from kiaar.extractors import optical, sar, thermal_hyper, weather_soil  # noqa: E402
from kiaar.extractors.sar import verify_nisar_cloud_subset_requirements  # noqa: E402
from kiaar.extractors.thermal_hyper import EMIT_TARGET_WAVELENGTHS_NM  # noqa: E402
from kiaar.indices import (  # noqa: E402
    compute_emit_narrowband_indices,
    compute_linear_sar_indices,
    compute_s2_optical_indices,
    compute_thermal_triangle_indices,
    harmonize_landsat_tm_to_oli,
)
from kiaar.provenance import REQUIRED_PROVENANCE_COLUMNS, build_provenance_record, validate_observation_frame  # noqa: E402
from kiaar.registry import FeatureRegistry  # noqa: E402
from kiaar.sources import SOURCES  # noqa: E402
from kiaar.spatial import KNOWN_RASTER_GRIDS, compute_affine_pixel_quality, load_provisional_plots  # noqa: E402
from kiaar.storage import read_partitioned_parquet, write_partitioned_parquet  # noqa: E402
from kiaar.temporal import (  # noqa: E402
    compute_causal_robust_z_and_percentile,
    compute_daily_gdd,
    compute_observation_derivatives,
    compute_orthogonal_climate_blocks,
)


class FoundationUnitTests(unittest.TestCase):
    """Offline unit tests covering registry, geometry, indices, causality, and Parquet lake."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = get_config(ROOT)

    def test_config_and_credential_safety(self) -> None:
        creds = self.cfg.check_credentials()
        self.assertEqual(creds.gee_project, self.cfg.gee_project)
        self.assertIsInstance(creds.gee_adc_present, bool)
        self.assertIsInstance(creds.earthdata_netrc_present, bool)
        self.assertIsInstance(creds.bhoonidhi_env_present, bool)
        self.assertEqual(len(StorageLayer), 6)
        self.assertTrue(hasattr(optical, "extract_s2_l2a_scenes"))
        self.assertTrue(hasattr(sar, "extract_s1_grd_passes"))
        self.assertTrue(hasattr(thermal_hyper, "extract_landsat_thermal_scenes"))
        self.assertTrue(hasattr(weather_soil, "extract_openmeteo_ifs"))

    def test_centralized_registry_and_variant_retention(self) -> None:
        reg = FeatureRegistry(self.cfg)
        counts = reg.summary_counts()
        self.assertGreaterEqual(counts["total_features"], 74)
        self.assertGreaterEqual(counts["total_sources"], 20)
        ids = set(reg.index_df["index_id"])
        for correlated_id in ("EX_NDVI_S2", "EX_EVI_S2", "CAND_S2_SAVI", "CAND_S2_MSAVI2", "CAND_S2_GNDVI", "CAND_S2_KNDVI"):
            self.assertIn(correlated_id, ids)
        self.assertIn("S2_L2A", SOURCES)
        self.assertIn("S1_GRD_DESC", SOURCES)
        self.assertEqual(SOURCES["FAO_WAPOR_L1"].native_resolution_m, 326.0)

    def test_provisional_80_plots_and_affine_pixel_audit(self) -> None:
        plots_full = load_provisional_plots(self.cfg, geometry_mode="full")
        plots_int5 = load_provisional_plots(self.cfg, geometry_mode="interior_5m")
        self.assertEqual(len(plots_full), 80)
        self.assertEqual(len(plots_int5), 80)
        self.assertTrue((plots_full["provisional_status"] == "PROVISIONAL_UNRECONCILED").all())
        self.assertIn("bisnal_009", set(plots_full["provisional_plot_id"]))
        self.assertNotEqual(plots_full.loc[plots_full["provisional_plot_id"] == "bisnal_009", "conflict_flag"].iloc[0], "")

        # Compute affine quality on first 5 plots (covers tiny bisnal_001/008/009 + medium/large)
        subset = plots_full.head(10)
        q_s2 = compute_affine_pixel_quality(subset, KNOWN_RASTER_GRIDS["S2_VNIR_10M"])
        q_tir = compute_affine_pixel_quality(subset, KNOWN_RASTER_GRIDS["LANDSAT_TIR_100M_NATIVE"])
        self.assertEqual(len(q_s2), 10)
        self.assertTrue((q_s2["n_center_in"] >= 5).all())
        self.assertTrue((q_tir["n_sub_50"] <= 1).all())

    def test_all_valid_indices_without_pruning(self) -> None:
        df = pd.DataFrame(
            {
                "B2": [0.04, 0.06],
                "B3": [0.07, 0.08],
                "B4": [0.05, 0.12],
                "B5": [0.09, 0.14],
                "B6": [0.22, 0.19],
                "B7": [0.28, 0.21],
                "B8": [0.42, 0.25],
                "B8A": [0.44, 0.26],
                "B11": [0.18, 0.24],
                "B12": [0.09, 0.17],
            }
        )
        idx = compute_s2_optical_indices(df)
        expected_cols = {
            "NDVI", "SAVI", "OSAVI", "MSAVI2", "NIRv", "kNDVI", "WDRVI", "EVI2",
            "GNDVI", "NDWI_McFeeters", "CI_green", "EVI", "NDVI_RE", "NDRE_B5",
            "IRECI", "S2REP", "NDMI", "NMDI", "GVMI", "NBR2", "OPTRAM_STR", "BSI", "VSDI",
        }
        self.assertTrue(expected_cols.issubset(set(idx.columns)))
        self.assertAlmostEqual(float(idx["GNDVI"].iloc[0]), -float(idx["NDWI_McFeeters"].iloc[0]), places=8)

        ls_tm = harmonize_landsat_tm_to_oli(pd.DataFrame({"SR_B1": [0.05], "SR_B2": [0.07], "SR_B3": [0.06], "SR_B4": [0.35], "SR_B5": [0.18], "SR_B7": [0.09]}))
        self.assertIn("B5", ls_tm.columns)

        sar = compute_linear_sar_indices(pd.Series([0.08, 0.12]), pd.Series([0.02, 0.04]))
        self.assertTrue({"sigma0_VV_lin", "RVI4S1", "CR_lin", "PRVI_approx", "DpRVIc_GRD"}.issubset(sar.columns))

        thm = compute_thermal_triangle_indices(pd.Series([35.0]), pd.Series([30.0]), pd.Series([0.6]), dry_edge=(42.0, -5.0), wet_edge=(30.0, -2.0))
        self.assertAlmostEqual(float(thm["delta_t_c"].iloc[0]), 5.0)
        self.assertTrue(0.0 <= float(thm["TVDI"].iloc[0]) <= 1.0)

        emit = compute_emit_narrowband_indices(pd.DataFrame({"R510": [0.05], "R531": [0.06], "R550": [0.08], "R570": [0.07], "R900": [0.42], "R970": [0.38], "R1510": [0.18], "R1680": [0.22]}))
        self.assertTrue({"WBI", "PRI", "CRI1_exact", "NDNI"}.issubset(emit.columns))
        self.assertEqual(len(EMIT_TARGET_WAVELENGTHS_NM), 9)

    def test_temporal_strict_causality_and_missingness_preserved(self) -> None:
        s_base = pd.Series([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        s_fut = pd.Series([0.2, 0.3, 0.4, 0.5, 99.0, 120.0])
        z1, p1 = compute_causal_robust_z_and_percentile(s_base, min_history=3)
        z2, p2 = compute_causal_robust_z_and_percentile(s_fut, min_history=3)
        self.assertTrue(np.isnan(z1.iloc[2]))
        self.assertAlmostEqual(float(z1.iloc[3]), float(z2.iloc[3]), places=8)
        self.assertAlmostEqual(float(p1.iloc[3]), float(p2.iloc[3]), places=8)

        gdd = compute_daily_gdd(pd.Series([34.0, 8.0]), pd.Series([20.0, 5.0]))
        self.assertAlmostEqual(float(gdd.iloc[0]), 17.0)
        self.assertAlmostEqual(float(gdd.iloc[1]), 0.0)

        dates = pd.date_range("2024-01-01", periods=35, freq="D")
        clim = pd.DataFrame({"provisional_plot_id": "p1", "date": dates, "precip_mm": np.ones(35), "et0_mm": np.ones(35) * 4.0, "vpd_kpa": np.ones(35) * 1.5})
        blocks = compute_orthogonal_climate_blocks(clim)
        self.assertIn("precip_mm_lag_0_3d", blocks.columns)
        self.assertAlmostEqual(float(blocks["precip_mm_lag_0_3d"].iloc[-1]), 4.0)

        obs = pd.DataFrame({"provisional_plot_id": ["p1", "p1", "p1"], "acquisition_date": ["2024-01-01", "2024-01-06", "2024-01-21"], "NDVI": [0.3, np.nan, 0.6]})
        deriv = compute_observation_derivatives(obs, value_cols=("NDVI",))
        self.assertTrue(pd.isna(deriv["NDVI_rate_per_day"].iloc[1]))

    def test_parquet_partitioned_roundtrip_and_immutability_guard(self) -> None:
        rec = build_provenance_record(
            provisional_plot_id="bisnal_001",
            provisional_status="PROVISIONAL_UNRECONCILED",
            geometry_mode="full",
            source_id="S2_L2A",
            sensor_id="Sentinel-2A",
            collection_id="COPERNICUS/S2_SR_HARMONIZED",
            acquisition_date="2024-01-15",
            native_resolution_m=10.0,
            effective_resolution_m=10.0,
            spatial_support_tier="PLOT_10M",
            qa_method="CS+_cdf>=0.65",
            valid_pixel_count=20,
            expected_pixel_count=21,
            usable_area_fraction=0.95,
            NDVI=0.72,
        )
        df = pd.DataFrame([rec])
        validate_observation_frame(df, strict=True)
        self.assertTrue(set(REQUIRED_PROVENANCE_COLUMNS).issubset(df.columns))

        with tempfile.TemporaryDirectory() as td:
            tmp_cfg = ProjectConfig(root_dir=Path(td))
            out_dir = write_partitioned_parquet(
                df,
                layer=StorageLayer.RAW_OBSERVATIONS,
                dataset_name="s2_smoke",
                config=tmp_cfg,
                overwrite_partitions=True,
            )
            self.assertTrue(out_dir.exists())
            loaded = read_partitioned_parquet(layer=StorageLayer.RAW_OBSERVATIONS, dataset_name="s2_smoke", config=tmp_cfg)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(str(loaded["provisional_plot_id"].iloc[0]), "bisnal_001")
            self.assertAlmostEqual(float(loaded["NDVI"].iloc[0]), 0.72, places=6)

        with self.assertRaises(PermissionError):
            write_partitioned_parquet(
                df,
                layer=StorageLayer.RAW_OBSERVATIONS,
                dataset_name="../../processed/forbidden_overwrite",
                config=self.cfg,
            )
        with self.assertRaises(PermissionError):
            write_partitioned_parquet(
                df,
                layer=StorageLayer.RAW_OBSERVATIONS,
                dataset_name="../processed/forbidden_escape",
                config=self.cfg,
            )

        nisar_status = verify_nisar_cloud_subset_requirements(self.cfg)
        self.assertTrue(nisar_status["requires_bbox_subsetting"])


class EarthEngineSmokeTests(unittest.TestCase):
    """Lightweight read-only Earth Engine connectivity and metadata smoke tests."""

    def test_ee_init_and_fc_conversion(self) -> None:
        if os.environ.get("KIAAR_SKIP_EE_TESTS") == "1":
            self.skipTest("KIAAR_SKIP_EE_TESTS=1")
        cfg = get_config(ROOT)
        if not cfg.check_credentials().gee_adc_present:
            self.skipTest("Earth Engine credentials absent locally")
        proj = initialize_ee(cfg)
        self.assertEqual(proj, cfg.gee_project)
        plots = load_provisional_plots(cfg).head(3)
        fc = gdf_to_ee_feature_collection(plots)
        self.assertEqual(fc.size().getInfo(), 3)
        self.assertGreater(len(iter_date_windows("2024-01-01", "2024-05-01")), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
