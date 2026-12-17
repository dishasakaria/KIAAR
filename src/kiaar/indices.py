"""Unified scientific index calculator across optical, SAR, thermal, and hyperspectral bands.

Retains all mathematically valid variants side by side (including correlated transforms)
with strict denominator guards and zero silent substitution of missing wavelengths.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(num: pd.Series, den: pd.Series, *, min_abs: float = 1e-6) -> pd.Series:
    valid = den.abs() >= min_abs
    out = pd.Series(np.nan, index=num.index, dtype="float64")
    out.loc[valid] = num.loc[valid] / den.loc[valid]
    return out


def _norm_diff(a: pd.Series, b: pd.Series) -> pd.Series:
    return _safe_div(a - b, a + b)


def harmonize_landsat_tm_to_oli(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Roy et al. (2016) OLS bandpass transformation to Landsat 5/7 TM/ETM+ SR bands.

    Expects scaled [0, 1] surface reflectance columns SR_B1..SR_B5, SR_B7 and writes
    OLI-equivalent columns B2..B7 (Blue, Green, Red, NIR, SWIR1, SWIR2).
    """
    coeffs = {
        "B2": ("SR_B1", 0.0003, 0.8474),
        "B3": ("SR_B2", 0.0088, 0.8483),
        "B4": ("SR_B3", 0.0061, 0.9047),
        "B5": ("SR_B4", 0.0412, 0.8462),
        "B6": ("SR_B5", 0.0254, 0.8937),
        "B7": ("SR_B7", 0.0172, 0.9071),
    }
    out = df.copy()
    for target, (src, intercept, slope) in coeffs.items():
        if src in out.columns:
            out[target] = intercept + slope * out[src].astype("float64")
    return out


def compute_s2_optical_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute full Sentinel-2 VNIR (10 m), Red-Edge (20 m B8A), SWIR, and pigment suite.

    Input band columns (B2..B8, B8A, B11, B12) must already be scaled to [0, 1] SR.
    Red-edge indices strictly use 20 m B8A alongside 20 m B5/B6/B7 rather than mixing 10 m B8.
    """
    out = pd.DataFrame(index=df.index)
    if {"B8", "B4"}.issubset(df.columns):
        b8, b4 = df["B8"].astype("float64"), df["B4"].astype("float64")
        ndvi = _norm_diff(b8, b4)
        out["NDVI"] = ndvi
        out["SAVI"] = _safe_div(1.5 * (b8 - b4), b8 + b4 + 0.5)
        out["OSAVI"] = _safe_div(1.16 * (b8 - b4), b8 + b4 + 0.16)
        disc = (2.0 * b8 + 1.0) ** 2 - 8.0 * (b8 - b4)
        msavi = pd.Series(np.nan, index=df.index, dtype="float64")
        pos = disc >= 0
        msavi.loc[pos] = 0.5 * (2.0 * b8.loc[pos] + 1.0 - np.sqrt(disc.loc[pos]))
        out["MSAVI2"] = msavi
        out["NIRv"] = ndvi * b8
        out["kNDVI"] = np.tanh(ndvi**2)
        out["WDRVI"] = _safe_div(0.1 * b8 - b4, 0.1 * b8 + b4)
        out["EVI2"] = _safe_div(2.5 * (b8 - b4), b8 + 2.4 * b4 + 1.0)

    if {"B8", "B3"}.issubset(df.columns):
        b8, b3 = df["B8"].astype("float64"), df["B3"].astype("float64")
        out["GNDVI"] = _norm_diff(b8, b3)
        out["NDWI_McFeeters"] = _norm_diff(b3, b8)
        out["CI_green"] = _safe_div(b8, b3, min_abs=1e-4) - 1.0

    if {"B8", "B4", "B2"}.issubset(df.columns):
        b8, b4, b2 = df["B8"].astype("float64"), df["B4"].astype("float64"), df["B2"].astype("float64")
        out["EVI"] = _safe_div(2.5 * (b8 - b4), b8 + 6.0 * b4 - 7.5 * b2 + 1.0)
        out["LAI_Boegh"] = (3.618 * out["EVI"] - 0.118).clip(lower=0.0)
        out["SIPI_approx"] = _safe_div(b8 - b2, b8 - b4, min_abs=0.01)

    if {"B2", "B3"}.issubset(df.columns):
        b2, b3 = df["B2"].astype("float64"), df["B3"].astype("float64")
        out["CRI1_approx"] = _safe_div(pd.Series(1.0, index=df.index), b2, min_abs=0.005) - _safe_div(
            pd.Series(1.0, index=df.index), b3, min_abs=0.005
        )

    if {"B8A", "B4"}.issubset(df.columns):
        out["NDVI_RE"] = _norm_diff(df["B8A"].astype("float64"), df["B4"].astype("float64"))

    if {"B8A", "B5", "B6", "B7", "B4"}.issubset(df.columns):
        b8a = df["B8A"].astype("float64")
        b5 = df["B5"].astype("float64")
        b6 = df["B6"].astype("float64")
        b7 = df["B7"].astype("float64")
        b4 = df["B4"].astype("float64")
        out["NDRE_B5"] = _norm_diff(b8a, b5)
        out["NDRE_B6"] = _norm_diff(b8a, b6)
        out["NDRE_B7"] = _norm_diff(b8a, b7)
        out["CI_rededge"] = _safe_div(b7, b5, min_abs=1e-4) - 1.0
        out["IRECI"] = _safe_div(b7 - b4, _safe_div(b5, b6, min_abs=1e-4), min_abs=1e-4)
        out["S2REP"] = 705.0 + 35.0 * _safe_div(0.5 * (b4 + b7) - b5, b6 - b5, min_abs=0.005)
        out["MTCI"] = _safe_div(b6 - b5, b5 - b4, min_abs=0.005)
        if "B3" in df.columns and "OSAVI" in out.columns:
            b3 = df["B3"].astype("float64")
            tcari = 3.0 * ((b5 - b4) - 0.2 * (b5 - b3) * _safe_div(b5, b4, min_abs=1e-4))
            out["TCARI_OSAVI"] = _safe_div(tcari, out["OSAVI"], min_abs=0.05)

    if {"B3", "B5"}.issubset(df.columns):
        out["ARI_approx"] = _safe_div(pd.Series(1.0, index=df.index), df["B3"].astype("float64"), min_abs=0.005) - _safe_div(
            pd.Series(1.0, index=df.index), df["B5"].astype("float64"), min_abs=0.005
        )

    if {"B2", "B4", "B6"}.issubset(df.columns):
        out["PSRI_approx"] = _safe_div(df["B4"].astype("float64") - df["B2"].astype("float64"), df["B6"].astype("float64"), min_abs=0.02)

    if {"B8A", "B11"}.issubset(df.columns):
        b8a, b11 = df["B8A"].astype("float64"), df["B11"].astype("float64")
        out["NDMI"] = _norm_diff(b8a, b11)
        out["MSI"] = _safe_div(b11, b8a, min_abs=1e-4)

    if {"B8A", "B11", "B12"}.issubset(df.columns):
        b8a, b11, b12 = df["B8A"].astype("float64"), df["B11"].astype("float64"), df["B12"].astype("float64")
        out["NMDI"] = _norm_diff(b8a, b11 - b12)
        out["GVMI"] = _safe_div((b8a + 0.1) - (b12 + 0.02), (b8a + 0.1) + (b12 + 0.02))
        out["NBR2"] = _norm_diff(b11, b12)
        out["OPTRAM_STR"] = _safe_div((1.0 - b12) ** 2, 2.0 * b12, min_abs=1e-4)

    if {"B2", "B4", "B8A", "B11"}.issubset(df.columns):
        b2, b4, b8a, b11 = df["B2"].astype("float64"), df["B4"].astype("float64"), df["B8A"].astype("float64"), df["B11"].astype("float64")
        out["BSI"] = _safe_div((b11 + b4) - (b8a + b2), (b11 + b4) + (b8a + b2))
        out["VSDI"] = 1.0 - ((b11 - b2) + (b4 - b2))

    return out


def compute_linear_sar_indices(vv_lin: pd.Series, vh_lin: pd.Series) -> pd.DataFrame:
    """Compute linear-power dual-pol SAR indices without dB averaging bias."""
    vv = vv_lin.astype("float64").where(vv_lin > 0)
    vh = vh_lin.astype("float64").where(vh_lin > 0)
    total = vv + vh
    q = _safe_div(vh, vv, min_abs=1e-8)

    out = pd.DataFrame(index=vv.index)
    out["sigma0_VV_lin"] = vv
    out["sigma0_VH_lin"] = vh
    out["sigma0_VV_db"] = 10.0 * np.log10(vv)
    out["sigma0_VH_db"] = 10.0 * np.log10(vh)
    out["SAR_Span"] = total
    out["PolDiff_lin"] = vv - vh
    out["CR_lin"] = q
    out["VV_VH_ratio_db"] = out["sigma0_VV_db"] - out["sigma0_VH_db"]
    out["RVI4S1"] = _safe_div(4.0 * vh, total, min_abs=1e-8)
    out["PRVI_approx"] = 1.0 - _safe_div(vv * vh, total**2, min_abs=1e-10)
    out["DpRVIc_GRD"] = _safe_div(q * (q + 3.0), (q + 1.0) ** 2, min_abs=1e-6)
    return out


def compute_thermal_triangle_indices(
    lst_c: pd.Series,
    tair_c: pd.Series,
    vi: pd.Series,
    *,
    dry_edge: tuple[float, float] | None = None,
    wet_edge: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Compute surface-air delta_T, NVSWI ratio, and optional TVDI from scene edges."""
    out = pd.DataFrame(index=lst_c.index)
    out["delta_t_c"] = lst_c.astype("float64") - tair_c.astype("float64")
    lst_k = lst_c.astype("float64") + 273.15
    out["VSWI"] = _safe_div(vi.astype("float64"), lst_k, min_abs=200.0)
    if dry_edge is not None and wet_edge is not None:
        a_d, b_d = dry_edge
        a_w, b_w = wet_edge
        t_dry = a_d + b_d * vi.astype("float64")
        t_wet = a_w + b_w * vi.astype("float64")
        out["TVDI"] = _safe_div(lst_c.astype("float64") - t_wet, t_dry - t_wet, min_abs=0.5).clip(0.0, 1.0)
    return out


def compute_emit_narrowband_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact-wavelength hyperspectral indices from EMIT narrowband reflectance columns."""
    out = pd.DataFrame(index=df.index)
    if {"R900", "R970"}.issubset(df.columns):
        out["WBI"] = _safe_div(df["R900"], df["R970"], min_abs=1e-4)
    if {"R531", "R570"}.issubset(df.columns):
        out["PRI"] = _norm_diff(df["R531"], df["R570"])
    if {"R510", "R550"}.issubset(df.columns):
        out["CRI1_exact"] = _safe_div(pd.Series(1.0, index=df.index), df["R510"], min_abs=0.005) - _safe_div(
            pd.Series(1.0, index=df.index), df["R550"], min_abs=0.005
        )
    if {"R1510", "R1680"}.issubset(df.columns):
        a = -np.log(df["R1510"].clip(lower=1e-4))
        b = -np.log(df["R1680"].clip(lower=1e-4))
        out["NDNI"] = _norm_diff(a, b)
    return out
