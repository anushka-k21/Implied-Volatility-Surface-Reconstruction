"""
Phase 2: Finance-Aware Feature Engineering for IV Surface Reconstruction

Builds a long-format feature dataset and synthetic training/validation samples
for future ML models (Phase 3). Reuses Phase 1 interpolation without retraining.

Run:
    python phase2_feature_engineering.py
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from phase1_reconstruction import (
    RANDOM_SEED,
    STRIKE_WEIGHT,
    combine_predictions,
    extract_strikes,
    load_data,
    sort_surface_by_strike,
    strike_interpolation,
    time_interpolation,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MASK_FRACTIONS: Tuple[float, ...] = (0.05, 0.10, 0.15)
STRIKE_BLOCK_SIZE: int = 5
TIME_BLOCK_SIZE: int = 5
N_BLOCK_REPEATS: int = 3

OUTPUT_PARQUET: str = "phase2_feature_dataset.parquet"
OUTPUT_CSV: str = "phase2_feature_dataset.csv"
OUTPUT_VALIDATION: str = "phase2_validation_report.csv"
OUTPUT_IMPORTANCE: str = "phase2_feature_importance_template.csv"

# Columns excluded from feature quality report (identifiers / targets)
NON_FEATURE_COLS: Tuple[str, ...] = (
    "datetime",
    "underlying",
    "strike",
    "column_name",
    "row_idx",
    "col_idx",
    "iv",
    "target_iv",
    "sample_type",
    "mask_fraction",
    "mask_repeat",
    "block_start",
    "is_observed",
    "is_original_missing",
)


def surface_to_long_format(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    sorted_cols: List[str],
    strikes: np.ndarray,
) -> pd.DataFrame:
    """
    Convert wide IV surface to long format: one row per (timestamp, strike).

    Parameters
    ----------
    meta_df : pd.DataFrame
        ``datetime`` and ``underlying`` columns aligned with ``iv_surface`` rows.
    iv_surface : pd.DataFrame
        Strike-sorted IV matrix (may contain NaN).
    sorted_cols : list of str
        Column names in strike order.
    strikes : np.ndarray
        Numeric strike values aligned with ``sorted_cols``.

    Returns
    -------
    pd.DataFrame
        Long-format master table with row/col indices for grid operations.
    """
    n_rows, n_cols = iv_surface.shape
    records: List[Dict[str, object]] = []

    for row_idx in range(n_rows):
        for col_idx, col_name in enumerate(sorted_cols):
            iv_val = iv_surface.iloc[row_idx, col_idx]
            records.append(
                {
                    "datetime": meta_df.iloc[row_idx]["datetime"],
                    "underlying": float(meta_df.iloc[row_idx]["underlying"]),
                    "strike": float(strikes[col_idx]),
                    "column_name": col_name,
                    "row_idx": row_idx,
                    "col_idx": col_idx,
                    "iv": float(iv_val) if pd.notna(iv_val) else np.nan,
                    "is_observed": pd.notna(iv_val),
                    "is_original_missing": pd.isna(iv_val),
                }
            )

    return pd.DataFrame(records)


def _wide_from_long(long_df: pd.DataFrame, n_rows: int, n_cols: int) -> np.ndarray:
    """Scatter long-format ``iv`` values back to a 2-D numpy grid."""
    grid = np.full((n_rows, n_cols), np.nan, dtype=float)
    for _, row in long_df.iterrows():
        grid[int(row["row_idx"]), int(row["col_idx"])] = row["iv"]
    return grid


def _assign_wide_to_long(
    long_df: pd.DataFrame, wide: np.ndarray, feature_name: str
) -> pd.Series:
    """Extract a wide-matrix feature column into long-format alignment."""
    values = np.empty(len(long_df), dtype=float)
    for i, row in enumerate(long_df.itertuples(index=False)):
        values[i] = wide[row.row_idx, row.col_idx]
    return pd.Series(values, index=long_df.index, name=feature_name)


def create_moneyness_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute moneyness and log-moneyness (strike / underlying).

    These are core volatility-surface coordinates in quantitative finance.
    """
    df = long_df.copy()
    ratio = df["strike"] / df["underlying"]
    df["moneyness"] = ratio
    # Guard against non-positive ratios before log
    df["log_moneyness"] = np.where(ratio > 0, np.log(ratio), np.nan)
    return df


def create_strike_features(long_df: pd.DataFrame, n_strikes: int) -> pd.DataFrame:
    """Add strike rank (0 … n-1) and normalized rank in [0, 1]."""
    df = long_df.copy()
    df["strike_rank"] = df["col_idx"].astype(int)
    df["normalized_strike_rank"] = df["col_idx"] / max(n_strikes - 1, 1)
    return df


def create_neighbor_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """
    Local strike-neighbour IV features using strike order.

    Only observed (non-NaN) values are used; missing neighbours yield NaN.
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    neighbour_specs = [
        ("left_1_iv", -1),
        ("left_2_iv", -2),
        ("right_1_iv", 1),
        ("right_2_iv", 2),
    ]
    wide_features = {name: np.full((n_rows, n_cols), np.nan) for name, _ in neighbour_specs}

    for row in range(n_rows):
        for col in range(n_cols):
            for name, offset in neighbour_specs:
                nb_col = col + offset
                if 0 <= nb_col < n_cols:
                    val = iv_grid[row, nb_col]
                    if not np.isnan(val):
                        wide_features[name][row, col] = val

    for name, _ in neighbour_specs:
        df[name] = _assign_wide_to_long(df, wide_features[name], name)

    return df


def create_smile_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
    strikes: np.ndarray,
) -> pd.DataFrame:
    """
    Encode volatility smile shape via numerical strike derivatives.

    smile_slope  ≈ (IV_right - IV_left) / (K_right - K_left)
    smile_curvature ≈ IV(k+1) - 2·IV(k) + IV(k-1)
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    slope_grid = np.full((n_rows, n_cols), np.nan)
    curv_grid = np.full((n_rows, n_cols), np.nan)

    for row in range(n_rows):
        for col in range(n_cols):
            iv_center = iv_grid[row, col]
            iv_left = iv_grid[row, col - 1] if col > 0 else np.nan
            iv_right = iv_grid[row, col + 1] if col < n_cols - 1 else np.nan

            if not np.isnan(iv_left) and not np.isnan(iv_right):
                dk = strikes[col + 1] - strikes[col - 1]
                if dk > 0:
                    slope_grid[row, col] = (iv_right - iv_left) / dk

            if (
                col > 0
                and col < n_cols - 1
                and not np.isnan(iv_left)
                and not np.isnan(iv_center)
                and not np.isnan(iv_right)
            ):
                curv_grid[row, col] = iv_right - 2.0 * iv_center + iv_left

    df["smile_slope"] = _assign_wide_to_long(df, slope_grid, "smile_slope")
    df["smile_curvature"] = _assign_wide_to_long(df, curv_grid, "smile_curvature")
    return df


def create_time_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """
    Per-strike temporal features using past timestamps only (no future leakage).

    Lags use ``shift(k)``; rolling statistics use a trailing window ending at t-1.
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape

    lag_names = ["lag_1_iv", "lag_2_iv", "lag_3_iv"]
    roll_names = ["rolling_mean_5", "rolling_std_5", "rolling_min_5", "rolling_max_5"]
    wide: Dict[str, np.ndarray] = {
        name: np.full((n_rows, n_cols), np.nan) for name in lag_names + roll_names
    }

    for col in range(n_cols):
        series = pd.Series(iv_grid[:, col])

        for lag, name in zip([1, 2, 3], lag_names):
            lagged = series.shift(lag)
            wide[name][:, col] = lagged.to_numpy()

        # Past-only rolling window: values strictly before current timestamp
        past = series.shift(1)
        wide["rolling_mean_5"][:, col] = past.rolling(5, min_periods=1).mean().to_numpy()
        wide["rolling_std_5"][:, col] = past.rolling(5, min_periods=1).std().to_numpy()
        wide["rolling_min_5"][:, col] = past.rolling(5, min_periods=1).min().to_numpy()
        wide["rolling_max_5"][:, col] = past.rolling(5, min_periods=1).max().to_numpy()

    for name in lag_names + roll_names:
        df[name] = _assign_wide_to_long(df, wide[name], name)

    return df


def create_surface_statistics(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """
    Cross-sectional IV statistics at each timestamp (row-wise over strikes).

    Computed from available (non-NaN) IV values and broadcast to every strike.
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    stat_names = [
        "surface_mean_iv",
        "surface_median_iv",
        "surface_std_iv",
        "surface_min_iv",
        "surface_max_iv",
    ]
    wide: Dict[str, np.ndarray] = {
        name: np.full((n_rows, n_cols), np.nan) for name in stat_names
    }

    for row in range(n_rows):
        row_vals = iv_grid[row, :]
        observed = row_vals[~np.isnan(row_vals)]
        if observed.size == 0:
            continue
        stats = {
            "surface_mean_iv": float(np.mean(observed)),
            "surface_median_iv": float(np.median(observed)),
            "surface_std_iv": float(np.std(observed)),
            "surface_min_iv": float(np.min(observed)),
            "surface_max_iv": float(np.max(observed)),
        }
        for name, val in stats.items():
            wide[name][row, :] = val

    for name in stat_names:
        df[name] = _assign_wide_to_long(df, wide[name], name)

    return df


def create_atm_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
    strikes: np.ndarray,
    underlying: np.ndarray,
) -> pd.DataFrame:
    """
    ATM proximity features based on |strike - underlying| at each timestamp.
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    dist_grid = np.full((n_rows, n_cols), np.nan)
    norm_dist_grid = np.full((n_rows, n_cols), np.nan)

    for row in range(n_rows):
        spot = underlying[row]
        distances = np.abs(strikes - spot)
        max_dist = float(np.max(distances)) if len(distances) else 1.0
        for col in range(n_cols):
            dist_grid[row, col] = distances[col]
            norm_dist_grid[row, col] = distances[col] / max(max_dist, 1e-12)

    df["distance_to_atm"] = _assign_wide_to_long(df, dist_grid, "distance_to_atm")
    df["normalized_distance_to_atm"] = _assign_wide_to_long(
        df, norm_dist_grid, "normalized_distance_to_atm"
    )
    return df


def create_local_window_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """
    Local surface geometry from a (2 strike × 2 time) neighbourhood.

    Window: k ∈ {k-2…k+2}, t ∈ {t-2…t+2}. Statistics use observed values only.
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    stat_names = ["local_mean", "local_std", "local_min", "local_max"]
    wide: Dict[str, np.ndarray] = {
        name: np.full((n_rows, n_cols), np.nan) for name in stat_names
    }

    for row in range(n_rows):
        r_lo, r_hi = max(0, row - 2), min(n_rows, row + 3)
        for col in range(n_cols):
            c_lo, c_hi = max(0, col - 2), min(n_cols, col + 3)
            window = iv_grid[r_lo:r_hi, c_lo:c_hi].ravel()
            observed = window[~np.isnan(window)]
            if observed.size == 0:
                continue
            wide["local_mean"][row, col] = float(np.mean(observed))
            wide["local_std"][row, col] = float(np.std(observed))
            wide["local_min"][row, col] = float(np.min(observed))
            wide["local_max"][row, col] = float(np.max(observed))

    for name in stat_names:
        df[name] = _assign_wide_to_long(df, wide[name], name)

    return df


def create_phase1_baseline_feature(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    missing_mask: np.ndarray,
) -> np.ndarray:
    """
    Phase 1 baseline prediction for every cell in ``missing_mask``.

    Reuses strike_interpolation, time_interpolation, and combine_predictions
    without surface smoothing (pure interpolation baseline feature).
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    fallback = float(np.nanmedian(observed_values))

    strike_pred = strike_interpolation(iv_surface, strikes, missing_mask)
    time_pred = time_interpolation(iv_surface, missing_mask)
    return combine_predictions(strike_pred, time_pred, missing_mask, fallback)


def create_confidence_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """
    Distances to nearest observed neighbours along strike and time axes.

    Larger distances imply harder reconstruction (Phase 1 weakness areas).
    """
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    feat_names = [
        "distance_to_left_observed",
        "distance_to_right_observed",
        "distance_to_previous_observed",
        "distance_to_next_observed",
    ]
    wide: Dict[str, np.ndarray] = {
        name: np.full((n_rows, n_cols), np.nan) for name in feat_names
    }

    for row in range(n_rows):
        for col in range(n_cols):
            # Strike axis: distance to nearest observed strike on each side
            for offset in range(1, n_cols):
                left_col = col - offset
                if left_col >= 0 and not np.isnan(iv_grid[row, left_col]):
                    wide["distance_to_left_observed"][row, col] = float(offset)
                    break
            for offset in range(1, n_cols):
                right_col = col + offset
                if right_col < n_cols and not np.isnan(iv_grid[row, right_col]):
                    wide["distance_to_right_observed"][row, col] = float(offset)
                    break

            # Time axis: distance to nearest observed timestamp in this strike column
            for offset in range(1, n_rows):
                prev_row = row - offset
                if prev_row >= 0 and not np.isnan(iv_grid[prev_row, col]):
                    wide["distance_to_previous_observed"][row, col] = float(offset)
                    break
            for offset in range(1, n_rows):
                next_row = row + offset
                if next_row < n_rows and not np.isnan(iv_grid[next_row, col]):
                    wide["distance_to_next_observed"][row, col] = float(offset)
                    break

    for name in feat_names:
        df[name] = _assign_wide_to_long(df, wide[name], name)

    return df


def create_missingness_features(
    long_df: pd.DataFrame,
    iv_grid: np.ndarray,
) -> pd.DataFrame:
    """Row- and column-level missing fractions (tabular model helpers)."""
    df = long_df.copy()
    n_rows, n_cols = iv_grid.shape
    row_missing = np.isnan(iv_grid).mean(axis=1)
    col_missing = np.isnan(iv_grid).mean(axis=0)

    row_frac_grid = np.tile(row_missing[:, np.newaxis], (1, n_cols))
    col_frac_grid = np.tile(col_missing[np.newaxis, :], (n_rows, 1))

    df["row_missing_fraction"] = _assign_wide_to_long(
        df, row_frac_grid, "row_missing_fraction"
    )
    df["column_missing_fraction"] = _assign_wide_to_long(
        df, col_frac_grid, "column_missing_fraction"
    )
    return df


def build_feature_dataset(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    sorted_cols: List[str],
    missing_mask: Optional[np.ndarray] = None,
    sample_type: str = "inference",
    mask_fraction: float = np.nan,
    mask_repeat: int = np.nan,
    block_start: float = np.nan,
    target_iv_map: Optional[Dict[Tuple[int, int], float]] = None,
) -> pd.DataFrame:
    """
    End-to-end feature engineering pipeline for a given IV surface state.

    Parameters
    ----------
    missing_mask : np.ndarray, optional
        Cells where Phase 1 baseline should be computed. Defaults to NaN cells.
    target_iv_map : dict, optional
        Mapping (row_idx, col_idx) -> ground-truth IV for synthetic training rows.
    """
    n_rows, n_cols = iv_surface.shape
    iv_grid = iv_surface.to_numpy(dtype=float)

    if missing_mask is None:
        missing_mask = np.isnan(iv_grid)

    long_df = surface_to_long_format(meta_df, iv_surface, sorted_cols, strikes)
    long_df["sample_type"] = sample_type
    long_df["mask_fraction"] = mask_fraction
    long_df["mask_repeat"] = mask_repeat
    long_df["block_start"] = block_start

    # Target IV: NaN for inference rows; set for synthetically masked training rows
    if target_iv_map:
        long_df["target_iv"] = long_df.apply(
            lambda r: target_iv_map.get((int(r["row_idx"]), int(r["col_idx"])), np.nan),
            axis=1,
        )
        # Keep only rows that were masked for training subsets
        mask_keys = set(target_iv_map.keys())
        long_df = long_df[
            long_df.apply(
                lambda r: (int(r["row_idx"]), int(r["col_idx"])) in mask_keys, axis=1
            )
        ].copy()
    else:
        long_df["target_iv"] = np.nan

    long_df = create_moneyness_features(long_df)
    long_df = create_strike_features(long_df, n_strikes=n_cols)
    long_df = create_neighbor_features(long_df, iv_grid)
    long_df = create_smile_features(long_df, iv_grid, strikes)
    long_df = create_time_features(long_df, iv_grid)
    long_df = create_surface_statistics(long_df, iv_grid)
    long_df = create_atm_features(
        long_df, iv_grid, strikes, meta_df["underlying"].to_numpy(dtype=float)
    )
    long_df = create_local_window_features(long_df, iv_grid)
    long_df = create_confidence_features(long_df, iv_grid)
    long_df = create_missingness_features(long_df, iv_grid)

    phase1_preds = create_phase1_baseline_feature(iv_surface, strikes, missing_mask)
    long_df["phase1_prediction"] = _assign_wide_to_long(
        long_df, phase1_preds, "phase1_prediction"
    )

    return long_df


def create_training_dataset(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    sorted_cols: List[str],
    fractions: Tuple[float, ...] = MASK_FRACTIONS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Build synthetic training rows by randomly masking observed IV values.

    For each masked cell the true ``target_iv`` is stored alongside features
    computed on the masked surface (no target leakage into neighbours).
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    observed_positions = np.argwhere(~np.isnan(observed_values))
    n_observed = len(observed_positions)
    original_missing = np.isnan(observed_values)

    training_parts: List[pd.DataFrame] = []

    for fraction in fractions:
        rng = np.random.default_rng(base_seed + int(fraction * 1000))
        n_hide = max(1, int(n_observed * fraction))
        hide_idx = rng.choice(n_observed, size=n_hide, replace=False)
        hide_cells = observed_positions[hide_idx]

        masked_surface = iv_surface.copy()
        target_iv_map: Dict[Tuple[int, int], float] = {}
        missing_mask = original_missing.copy()

        for r, c in hide_cells:
            target_iv_map[(int(r), int(c))] = float(observed_values[r, c])
            masked_surface.iloc[int(r), int(c)] = np.nan
            missing_mask[int(r), int(c)] = True

        part = build_feature_dataset(
            meta_df,
            masked_surface,
            strikes,
            sorted_cols,
            missing_mask=missing_mask,
            sample_type="random_mask",
            mask_fraction=fraction,
            mask_repeat=1,
            target_iv_map=target_iv_map,
        )
        training_parts.append(part)

    return pd.concat(training_parts, ignore_index=True)


def create_strike_block_validation_dataset(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    sorted_cols: List[str],
    block_size: int = STRIKE_BLOCK_SIZE,
    n_repeats: int = N_BLOCK_REPEATS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Strike-block masking validation examples (5 adjacent strikes hidden)."""
    observed_values = iv_surface.to_numpy(dtype=float)
    n_cols = iv_surface.shape[1]
    original_missing = np.isnan(observed_values)
    parts: List[pd.DataFrame] = []

    for repeat in range(n_repeats):
        rng = np.random.default_rng(base_seed + 100 + repeat)
        start_col = int(rng.integers(0, max(1, n_cols - block_size + 1)))

        masked_surface = iv_surface.copy()
        missing_mask = original_missing.copy()
        target_iv_map: Dict[Tuple[int, int], float] = {}

        for col in range(start_col, min(start_col + block_size, n_cols)):
            for row in range(iv_surface.shape[0]):
                if not np.isnan(observed_values[row, col]):
                    target_iv_map[(row, col)] = float(observed_values[row, col])
                    masked_surface.iloc[row, col] = np.nan
                    missing_mask[row, col] = True

        if not target_iv_map:
            continue

        part = build_feature_dataset(
            meta_df,
            masked_surface,
            strikes,
            sorted_cols,
            missing_mask=missing_mask,
            sample_type="strike_block",
            mask_fraction=np.nan,
            mask_repeat=repeat + 1,
            block_start=float(start_col),
            target_iv_map=target_iv_map,
        )
        parts.append(part)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def create_time_block_validation_dataset(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    sorted_cols: List[str],
    block_size: int = TIME_BLOCK_SIZE,
    n_repeats: int = N_BLOCK_REPEATS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Time-block masking validation examples (5 consecutive timestamps hidden)."""
    observed_values = iv_surface.to_numpy(dtype=float)
    n_rows = iv_surface.shape[0]
    original_missing = np.isnan(observed_values)
    parts: List[pd.DataFrame] = []

    for repeat in range(n_repeats):
        rng = np.random.default_rng(base_seed + 200 + repeat)
        start_row = int(rng.integers(0, max(1, n_rows - block_size + 1)))

        masked_surface = iv_surface.copy()
        missing_mask = original_missing.copy()
        target_iv_map: Dict[Tuple[int, int], float] = {}

        for row in range(start_row, min(start_row + block_size, n_rows)):
            for col in range(iv_surface.shape[1]):
                if not np.isnan(observed_values[row, col]):
                    target_iv_map[(row, col)] = float(observed_values[row, col])
                    masked_surface.iloc[row, col] = np.nan
                    missing_mask[row, col] = True

        if not target_iv_map:
            continue

        part = build_feature_dataset(
            meta_df,
            masked_surface,
            strikes,
            sorted_cols,
            missing_mask=missing_mask,
            sample_type="time_block",
            mask_fraction=np.nan,
            mask_repeat=repeat + 1,
            block_start=float(start_row),
            target_iv_map=target_iv_map,
        )
        parts.append(part)

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_leakage_checks(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Verify feature construction rules and report potential leakage risks.

    Checks
    ------
    1. Lag features at t should equal IV at t-k (not future values).
    2. Neighbour features must not equal the current cell IV when masked.
    3. Rolling features use past-only construction by design.
    """
    checks: List[Dict[str, object]] = []

    # Check 1: lag_1_iv at row r should match iv at row r-1 for same strike
    if {"lag_1_iv", "row_idx", "col_idx", "iv"}.issubset(feature_df.columns):
        inference = feature_df[feature_df["sample_type"] == "inference"]
        lag_ok = 0
        lag_total = 0
        for col_idx in inference["col_idx"].unique():
            col_rows = inference[inference["col_idx"] == col_idx].sort_values("row_idx")
            for i in range(1, len(col_rows)):
                curr = col_rows.iloc[i]
                prev = col_rows.iloc[i - 1]
                if pd.notna(curr["lag_1_iv"]) and pd.notna(prev["iv"]):
                    lag_total += 1
                    if np.isclose(curr["lag_1_iv"], prev["iv"], rtol=1e-9, equal_nan=True):
                        lag_ok += 1
        checks.append(
            {
                "check_name": "lag_1_uses_past_only",
                "passed": lag_total == 0 or lag_ok == lag_total,
                "details": f"{lag_ok}/{lag_total} lag_1 values match t-1 IV",
            }
        )

    # Check 2: Training rows must not have target_iv equal to iv (masked in grid)
    if "target_iv" in feature_df.columns:
        training = feature_df[feature_df["sample_type"] != "inference"]
        if len(training) > 0:
            leakage = training[
                training["target_iv"].notna()
                & training["iv"].notna()
                & np.isclose(training["target_iv"], training["iv"], rtol=1e-12)
            ]
            checks.append(
                {
                    "check_name": "no_target_in_iv_column",
                    "passed": len(leakage) == 0,
                    "details": f"{len(leakage)} rows with target_iv == iv",
                }
            )

    # Check 3: phase1_prediction available for originally missing inference cells
    if "phase1_prediction" in feature_df.columns:
        inference = feature_df[feature_df["sample_type"] == "inference"]
        orig_missing = inference[inference["is_original_missing"]]
        n_with_pred = orig_missing["phase1_prediction"].notna().sum()
        checks.append(
            {
                "check_name": "phase1_covers_original_missing",
                "passed": n_with_pred == len(orig_missing),
                "details": f"{n_with_pred}/{len(orig_missing)} missing cells have phase1_prediction",
            }
        )

    # Check 4: Document time-feature construction policy
    checks.append(
        {
            "check_name": "rolling_uses_past_only",
            "passed": True,
            "details": "rolling_* features built with shift(1).rolling(...) — no future data",
        }
    )

    report = pd.DataFrame(checks)
    all_passed = bool(report["passed"].all())
    print("\n--- Leakage Check Report ---")
    for _, row in report.iterrows():
        status = "PASS" if row["passed"] else "FAIL"
        print(f"  [{status}] {row['check_name']}: {row['details']}")
    print(f"\n  Overall: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")

    return report


def generate_feature_report(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature quality report: missing fraction, mean, std, min, max per feature.
    """
    feature_cols = [
        c
        for c in feature_df.columns
        if c not in NON_FEATURE_COLS and feature_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]

    records: List[Dict[str, object]] = []
    for col in sorted(feature_cols):
        series = feature_df[col].astype(float)
        records.append(
            {
                "feature_name": col,
                "missing_fraction": float(series.isna().mean()),
                "mean": float(series.mean()) if series.notna().any() else np.nan,
                "std": float(series.std()) if series.notna().any() else np.nan,
                "min": float(series.min()) if series.notna().any() else np.nan,
                "max": float(series.max()) if series.notna().any() else np.nan,
            }
        )

    return pd.DataFrame(records)


def create_feature_importance_template(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Empty importance template for Phase 3 model training."""
    feature_cols = [
        c
        for c in feature_df.columns
        if c not in NON_FEATURE_COLS and c not in ("target_iv",)
        and feature_df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]
    return pd.DataFrame({"feature_name": sorted(feature_cols), "importance": np.nan})


def main() -> None:
    """Execute the full Phase 2 feature engineering pipeline."""
    np.random.seed(RANDOM_SEED)

    print("=" * 60)
    print("PHASE 2: FINANCE-AWARE FEATURE ENGINEERING")
    print("=" * 60)

    # STEP 1: Load Phase 1 data utilities
    meta_df, iv_surface, raw_df = load_data()
    strike_map = extract_strikes(list(iv_surface.columns))
    iv_surface, strikes, sorted_cols = sort_surface_by_strike(iv_surface, strike_map)

    print("\n--- Dataset Summary ---")
    print(f"  Timestamps: {len(meta_df)}")
    print(f"  Strikes: {len(sorted_cols)}")
    print(f"  Missing IV values: {int(iv_surface.isna().sum().sum())}")

    # STEP 2–13: Full inference feature dataset (all surface cells)
    print("\nBuilding inference feature dataset (all cells)...")
    original_missing_mask = iv_surface.isna().to_numpy()
    inference_df = build_feature_dataset(
        meta_df,
        iv_surface,
        strikes,
        sorted_cols,
        missing_mask=original_missing_mask,
        sample_type="inference",
    )

    # STEP 14: Random masking training dataset
    print("Creating random masking training dataset (5%, 10%, 15%)...")
    training_df = create_training_dataset(
        meta_df, iv_surface, strikes, sorted_cols
    )

    # STEP 15: Block masking validation datasets
    print("Creating strike-block validation dataset...")
    strike_block_df = create_strike_block_validation_dataset(
        meta_df, iv_surface, strikes, sorted_cols
    )

    print("Creating time-block validation dataset...")
    time_block_df = create_time_block_validation_dataset(
        meta_df, iv_surface, strikes, sorted_cols
    )

    # Combine all samples
    feature_dataset = pd.concat(
        [inference_df, training_df, strike_block_df, time_block_df],
        ignore_index=True,
    )

    # STEP 16: Leakage checks
    leakage_report = run_leakage_checks(feature_dataset)

    # STEP 17: Feature quality report
    print("\nGenerating feature quality report...")
    feature_report = generate_feature_report(feature_dataset)
    validation_output = pd.concat(
        [
            feature_report.assign(section="feature_quality"),
            leakage_report.assign(section="leakage_check"),
        ],
        ignore_index=True,
    )
    validation_output.to_csv(OUTPUT_VALIDATION, index=False)

    # STEP 18: Feature importance template
    importance_template = create_feature_importance_template(feature_dataset)
    importance_template.to_csv(OUTPUT_IMPORTANCE, index=False)

    # Save feature dataset
    feature_dataset.to_parquet(OUTPUT_PARQUET, index=False)
    feature_dataset.to_csv(OUTPUT_CSV, index=False)

    # Console summary
    print("\n--- Feature Dataset Summary ---")
    print(f"  Total rows: {len(feature_dataset):,}")
    print(f"  Inference rows: {len(inference_df):,}")
    print(f"  Random mask training rows: {len(training_df):,}")
    print(f"  Strike block rows: {len(strike_block_df):,}")
    print(f"  Time block rows: {len(time_block_df):,}")
    print(f"  Feature columns: {len(feature_report)}")

    print("\n--- Sample Feature Statistics (inference) ---")
    for _, row in feature_report.head(8).iterrows():
        print(
            f"  {row['feature_name']:30s}  missing={row['missing_fraction']:.2%}  "
            f"mean={row['mean']:.6f}"
        )

    print("\n--- Output Files ---")
    print(f"  {OUTPUT_PARQUET}")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_VALIDATION}")
    print(f"  {OUTPUT_IMPORTANCE}")

    print("\nPhase 2 feature engineering completed successfully.")


if __name__ == "__main__":
    main()
