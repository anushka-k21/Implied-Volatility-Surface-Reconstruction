"""
Phase 1: Implied Volatility Surface Reconstruction (Financial Baseline)

Reconstructs missing implied volatility values using strike-wise PCHIP
interpolation, time-wise interpolation, weighted combination, and conservative
surface smoothing. No machine learning models are used.

Run:
    python phase1_reconstruction.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
STRIKE_WEIGHT: float = 0.7
TIME_WEIGHT: float = 0.3
MASK_FRACTIONS: Tuple[float, ...] = (0.05, 0.10, 0.15)
N_MASK_REPEATS: int = 5
STRIKE_BLOCK_SIZE: int = 5
TIME_BLOCK_SIZE: int = 5
N_BLOCK_REPEATS: int = 5

DATASET_PATH: str = "dataset.csv"
SUBMISSION_TEMPLATE_PATH: str = "sandbox_submission.csv"
OUTPUT_SUBMISSION_PATH: str = "phase1_submission.csv"
OUTPUT_VALIDATION_PATH: str = "phase1_validation_report.csv"

# Regex: NIFTY + expiry (DDMONYY) + numeric strike + CE/PE suffix
STRIKE_PATTERN = re.compile(r"NIFTY\d{2}[A-Z]{3}\d{2}(\d+)(?:CE|PE)$", re.IGNORECASE)


def load_data() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Load the IV dataset and submission template.

    Returns
    -------
    meta_df : pd.DataFrame
        Columns ``datetime`` and ``underlying`` (price).
    iv_surface : pd.DataFrame
        Strike-sorted IV surface indexed by row position; columns are
        original option identifiers.
    raw_df : pd.DataFrame
        Full raw dataset as loaded from CSV (for inspection output).
    """
    raw_df = pd.read_csv(DATASET_PATH)

    # Support both ``underlying`` and ``underlying_price`` column names
    underlying_col = "underlying" if "underlying" in raw_df.columns else "underlying_price"

    meta_df = raw_df[["datetime", underlying_col]].copy()
    meta_df = meta_df.rename(columns={underlying_col: "underlying"})

    strike_cols = [c for c in raw_df.columns if c not in ("datetime", underlying_col)]
    iv_surface = raw_df[strike_cols].copy()

    return meta_df, iv_surface, raw_df


def extract_strikes(column_names: List[str]) -> Dict[str, float]:
    """
    Map each option column name to its numeric strike using regex.

    Example
    -------
    ``NIFTY27JAN2625200CE`` -> ``25200.0``
    """
    strike_map: Dict[str, float] = {}
    for col in column_names:
        match = STRIKE_PATTERN.search(col)
        if match is None:
            raise ValueError(f"Could not extract strike from column name: {col}")
        strike_map[col] = float(match.group(1))
    return strike_map


def sort_surface_by_strike(
    iv_surface: pd.DataFrame, strike_map: Dict[str, float]
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    Reorder IV columns in ascending strike order (required for interpolation).
    """
    sorted_cols = sorted(iv_surface.columns, key=lambda c: strike_map[c])
    strikes = np.array([strike_map[c] for c in sorted_cols], dtype=float)
    return iv_surface[sorted_cols].copy(), strikes, sorted_cols


def _nearest_extrapolate(strike: float, x_obs: np.ndarray, y_obs: np.ndarray) -> float:
    """Nearest-neighbour extrapolation outside the observed strike range."""
    nearest_idx = int(np.argmin(np.abs(x_obs - strike)))
    return float(y_obs[nearest_idx])


def _pchip_predict(
    strikes: np.ndarray,
    values: np.ndarray,
    target_strikes: np.ndarray,
) -> np.ndarray:
    """
    PCHIP interpolation along strike for a single timestamp.

    Uses only non-NaN observed values. Applies nearest-value extrapolation
    when the target strike lies outside the observed range.
    """
    observed_mask = ~np.isnan(values)
    n_obs = int(observed_mask.sum())

    if n_obs == 0:
        return np.full(len(target_strikes), np.nan)
    if n_obs == 1:
        return np.full(len(target_strikes), values[observed_mask][0])

    x_obs = strikes[observed_mask]
    y_obs = values[observed_mask]

    # Sort by strike (PCHIP requires increasing x)
    order = np.argsort(x_obs)
    x_obs = x_obs[order]
    y_obs = y_obs[order]

    interpolator = PchipInterpolator(x_obs, y_obs, extrapolate=False)

    predictions = np.empty(len(target_strikes), dtype=float)
    for i, strike in enumerate(target_strikes):
        if strike < x_obs[0] or strike > x_obs[-1]:
            predictions[i] = _nearest_extrapolate(strike, x_obs, y_obs)
        else:
            predictions[i] = float(interpolator(strike))

    return predictions


def strike_interpolation(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    missing_mask: np.ndarray,
) -> np.ndarray:
    """
    Method A: row-wise PCHIP interpolation IV = f(strike).

    Parameters
    ----------
    missing_mask : bool array, same shape as iv_surface
        True where a prediction is needed (original missing or artificially masked).
    """
    strike_pred = np.full(iv_surface.shape, np.nan, dtype=float)
    values = iv_surface.to_numpy(dtype=float)

    for row_idx in range(values.shape[0]):
        row_values = values[row_idx]
        row_missing = missing_mask[row_idx]
        if not row_missing.any():
            continue

        # PCHIP uses observed (non-missing, non-masked) values in this row
        row_observed = ~np.isnan(row_values)
        if not row_observed.any():
            continue

        preds = _pchip_predict(strikes, row_values, strikes)
        strike_pred[row_idx, row_missing] = preds[row_missing]

    return strike_pred


def time_interpolation(
    iv_surface: pd.DataFrame,
    missing_mask: np.ndarray,
) -> np.ndarray:
    """
    Method B: column-wise temporal interpolation IV = f(time).

    Uses pandas linear interpolation on each strike column, considering
    only observed (non-NaN) values at each timestamp.
    """
    time_pred = np.full(iv_surface.shape, np.nan, dtype=float)

    for col_idx in range(iv_surface.shape[1]):
        series = iv_surface.iloc[:, col_idx].astype(float)
        observed = ~series.isna()

        if observed.sum() == 0:
            continue
        if observed.sum() == 1:
            fill_value = float(series.dropna().iloc[0])
            col_missing = missing_mask[:, col_idx]
            time_pred[col_missing, col_idx] = fill_value
            continue

        # Linear interpolation along time; NaN gaps are filled from neighbours
        temp_series = series.interpolate(method="linear", limit_direction="both")
        temp_series = temp_series.ffill().bfill()

        col_missing = missing_mask[:, col_idx]
        time_pred[col_missing, col_idx] = temp_series.to_numpy()[col_missing]

    return time_pred


def combine_predictions(
    strike_pred: np.ndarray,
    time_pred: np.ndarray,
    missing_mask: np.ndarray,
    fallback: float,
) -> np.ndarray:
    """
    Weighted combination: 0.7 * strike + 0.3 * time.

    If one estimate is unavailable, use the other. Never leave NaN.
    """
    combined = np.full(strike_pred.shape, np.nan, dtype=float)

    has_strike = ~np.isnan(strike_pred)
    has_time = ~np.isnan(time_pred)
    both = has_strike & has_time
    strike_only = has_strike & ~has_time
    time_only = has_time & ~has_strike

    combined[both] = (
        STRIKE_WEIGHT * strike_pred[both] + TIME_WEIGHT * time_pred[both]
    )
    combined[strike_only] = strike_pred[strike_only]
    combined[time_only] = time_pred[time_only]

    # Final safety net: global median of observed IV as last resort
    still_nan = missing_mask & np.isnan(combined)
    if still_nan.any():
        combined[still_nan] = fallback

    return combined


def surface_smoothing(
    predictions: np.ndarray,
    predicted_mask: np.ndarray,
    observed_values: np.ndarray,
) -> np.ndarray:
    """
    Conservative local median smoothing applied only to predicted cells.

    Observed values in the working surface are never modified.
    """
    smoothed = predictions.copy()
    n_rows, n_cols = predictions.shape

    for row in range(n_rows):
        for col in range(n_cols):
            if not predicted_mask[row, col]:
                continue

            # 3x3 neighbourhood (clamped to surface bounds)
            row_lo = max(0, row - 1)
            row_hi = min(n_rows, row + 2)
            col_lo = max(0, col - 1)
            col_hi = min(n_cols, col + 2)

            neighbours: List[float] = []
            for r in range(row_lo, row_hi):
                for c in range(col_lo, col_hi):
                    if predicted_mask[r, c]:
                        neighbours.append(predictions[r, c])
                    elif not np.isnan(observed_values[r, c]):
                        neighbours.append(observed_values[r, c])

            if neighbours:
                smoothed[row, col] = float(np.median(neighbours))

    return smoothed


def reconstruct_surface(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    missing_mask: np.ndarray,
    apply_smoothing: bool = True,
) -> np.ndarray:
    """
    Full Phase 1 reconstruction pipeline for a given missing-value mask.
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    fallback = float(np.nanmedian(observed_values))

    strike_pred = strike_interpolation(iv_surface, strikes, missing_mask)
    time_pred = time_interpolation(iv_surface, missing_mask)
    combined = combine_predictions(strike_pred, time_pred, missing_mask, fallback)

    if apply_smoothing:
        combined = surface_smoothing(combined, missing_mask, observed_values)

    return combined


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, and MAPE for validation."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    # MAPE: avoid division by zero
    nonzero = np.abs(y_true) > 1e-12
    if nonzero.any():
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
    else:
        mape = float("nan")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape}


def evaluate_masking(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    fractions: Tuple[float, ...] = MASK_FRACTIONS,
    n_repeats: int = N_MASK_REPEATS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Random point masking validation.

    Randomly hide ``fraction`` of observed IV values, reconstruct, and
    compare against ground truth. Repeated with different seeds.
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    observed_positions = np.argwhere(~np.isnan(observed_values))
    n_observed = len(observed_positions)

    records: List[Dict[str, object]] = []

    for fraction in fractions:
        for repeat in range(n_repeats):
            seed = base_seed + repeat + int(fraction * 1000)
            rng = np.random.default_rng(seed)

            n_hide = max(1, int(n_observed * fraction))
            hide_idx = rng.choice(n_observed, size=n_hide, replace=False)
            hide_cells = observed_positions[hide_idx]

            # Build masked surface
            masked_surface = iv_surface.copy()
            true_values: List[float] = []
            missing_mask = np.isnan(observed_values)

            for r, c in hide_cells:
                true_values.append(observed_values[r, c])
                masked_surface.iloc[r, c] = np.nan
                missing_mask[r, c] = True

            predictions = reconstruct_surface(masked_surface, strikes, missing_mask)
            y_pred = np.array([predictions[r, c] for r, c in hide_cells])
            y_true = np.array(true_values)

            metrics = _compute_metrics(y_true, y_pred)
            records.append(
                {
                    "validation_type": "random_point_masking",
                    "mask_fraction": fraction,
                    "repeat": repeat + 1,
                    "n_masked": n_hide,
                    **metrics,
                }
            )

    return pd.DataFrame(records)


def evaluate_strike_block_masking(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    block_size: int = STRIKE_BLOCK_SIZE,
    n_repeats: int = N_BLOCK_REPEATS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Hide consecutive strike columns, reconstruct, and measure error.
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    n_cols = iv_surface.shape[1]
    records: List[Dict[str, object]] = []

    for repeat in range(n_repeats):
        rng = np.random.default_rng(base_seed + 100 + repeat)
        start_col = int(rng.integers(0, max(1, n_cols - block_size + 1)))
        end_col = min(start_col + block_size, n_cols)

        masked_surface = iv_surface.copy()
        missing_mask = np.isnan(observed_values)
        true_values: List[float] = []
        hide_cells: List[Tuple[int, int]] = []

        for col in range(start_col, end_col):
            for row in range(iv_surface.shape[0]):
                if not np.isnan(observed_values[row, col]):
                    true_values.append(observed_values[row, col])
                    masked_surface.iloc[row, col] = np.nan
                    missing_mask[row, col] = True
                    hide_cells.append((row, col))

        if not hide_cells:
            continue

        predictions = reconstruct_surface(masked_surface, strikes, missing_mask)
        y_pred = np.array([predictions[r, c] for r, c in hide_cells])
        y_true = np.array(true_values)

        metrics = _compute_metrics(y_true, y_pred)
        records.append(
            {
                "validation_type": "strike_block_masking",
                "block_size": block_size,
                "start_col": start_col,
                "repeat": repeat + 1,
                "n_masked": len(hide_cells),
                **{k: v for k, v in metrics.items() if k != "MAPE"},
            }
        )

    return pd.DataFrame(records)


def evaluate_time_block_masking(
    iv_surface: pd.DataFrame,
    strikes: np.ndarray,
    block_size: int = TIME_BLOCK_SIZE,
    n_repeats: int = N_BLOCK_REPEATS,
    base_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Hide consecutive timestamps, reconstruct, and measure error.
    """
    observed_values = iv_surface.to_numpy(dtype=float)
    n_rows = iv_surface.shape[0]
    records: List[Dict[str, object]] = []

    for repeat in range(n_repeats):
        rng = np.random.default_rng(base_seed + 200 + repeat)
        start_row = int(rng.integers(0, max(1, n_rows - block_size + 1)))
        end_row = min(start_row + block_size, n_rows)

        masked_surface = iv_surface.copy()
        missing_mask = np.isnan(observed_values)
        true_values: List[float] = []
        hide_cells: List[Tuple[int, int]] = []

        for row in range(start_row, end_row):
            for col in range(iv_surface.shape[1]):
                if not np.isnan(observed_values[row, col]):
                    true_values.append(observed_values[row, col])
                    masked_surface.iloc[row, col] = np.nan
                    missing_mask[row, col] = True
                    hide_cells.append((row, col))

        if not hide_cells:
            continue

        predictions = reconstruct_surface(masked_surface, strikes, missing_mask)
        y_pred = np.array([predictions[r, c] for r, c in hide_cells])
        y_true = np.array(true_values)

        metrics = _compute_metrics(y_true, y_pred)
        records.append(
            {
                "validation_type": "time_block_masking",
                "block_size": block_size,
                "start_row": start_row,
                "repeat": repeat + 1,
                "n_masked": len(hide_cells),
                **{k: v for k, v in metrics.items() if k != "MAPE"},
            }
        )

    return pd.DataFrame(records)


def _save_surface_diagnostic(
    iv_surface: pd.DataFrame,
    predictions: np.ndarray,
    missing_mask: np.ndarray,
    output_path: str = "phase1_surface_diagnostic.png",
) -> None:
    """Save a heatmap of the reconstructed IV surface (matplotlib diagnostic)."""
    full_surface = iv_surface.to_numpy(dtype=float).copy()
    full_surface[missing_mask] = predictions[missing_mask]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(full_surface, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xlabel("Strike index (sorted)")
    ax.set_ylabel("Timestamp index")
    ax.set_title("Reconstructed IV Surface (Phase 1)")
    plt.colorbar(im, ax=ax, label="Implied Volatility")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)


def _ensure_submission_template(
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    sorted_cols: List[str],
) -> pd.DataFrame:
    """
    Load sandbox_submission.csv or build it from missing cells in the dataset.

    Id format: ``{datetime}||{column_name}``
    """
    template_path = Path(SUBMISSION_TEMPLATE_PATH)
    if template_path.exists():
        return pd.read_csv(SUBMISSION_TEMPLATE_PATH)

    # Auto-generate template when sandbox_submission.csv is absent
    ids: List[str] = []
    datetimes = meta_df["datetime"].astype(str).tolist()
    values_arr = iv_surface[sorted_cols].to_numpy()

    for row_idx, dt in enumerate(datetimes):
        for col_idx, col in enumerate(sorted_cols):
            if np.isnan(values_arr[row_idx, col_idx]):
                ids.append(f"{dt}||{col}")

    template = pd.DataFrame({"id": ids, "value": np.nan})
    template.to_csv(SUBMISSION_TEMPLATE_PATH, index=False)
    print(f"Generated {SUBMISSION_TEMPLATE_PATH} from dataset missing cells ({len(ids)} rows).")
    return template


def create_submission(
    submission_template: pd.DataFrame,
    meta_df: pd.DataFrame,
    iv_surface: pd.DataFrame,
    sorted_cols: List[str],
    predictions: np.ndarray,
) -> pd.DataFrame:
    """
    Map submission ids to reconstructed IV values and build the output file.
    """
    datetime_to_row = {
        str(dt): idx for idx, dt in enumerate(meta_df["datetime"].astype(str))
    }
    col_to_idx = {col: idx for idx, col in enumerate(sorted_cols)}

    pred_values: List[float] = []
    for cell_id in submission_template["id"]:
        dt_str, col_name = cell_id.split("||", maxsplit=1)
        row_idx = datetime_to_row[dt_str]
        col_idx = col_to_idx[col_name]
        pred_values.append(float(predictions[row_idx, col_idx]))

    submission = pd.DataFrame({"id": submission_template["id"], "value": pred_values})
    return submission


def _print_validation_summary(report: pd.DataFrame) -> None:
    """Print averaged validation metrics to console."""
    print("\n--- Validation Metrics ---")

    for vtype in report["validation_type"].unique():
        subset = report[report["validation_type"] == vtype]
        print(f"\n  [{vtype}]")

        if vtype == "random_point_masking":
            for fraction in sorted(subset["mask_fraction"].unique()):
                frac_subset = subset[subset["mask_fraction"] == fraction]
                print(f"    Mask fraction {fraction:.0%} (avg over {len(frac_subset)} runs):")
                for metric in ("MSE", "RMSE", "MAE", "MAPE"):
                    if metric in frac_subset.columns:
                        print(f"      {metric}: {frac_subset[metric].mean():.8f}")
        else:
            for metric in ("MSE", "RMSE", "MAE"):
                if metric in subset.columns:
                    print(f"    Avg {metric} (over {len(subset)} runs): {subset[metric].mean():.8f}")


def main() -> None:
    """Execute the full Phase 1 pipeline end-to-end."""
    np.random.seed(RANDOM_SEED)

    # ------------------------------------------------------------------ STEP 1
    print("=" * 60)
    print("PHASE 1: IV SURFACE RECONSTRUCTION (FINANCIAL BASELINE)")
    print("=" * 60)

    meta_df, iv_surface, raw_df = load_data()
    n_timestamps = len(meta_df)
    n_strike_cols = iv_surface.shape[1]
    total_missing = int(iv_surface.isna().sum().sum())

    print("\n--- Dataset Summary ---")
    print(f"  Shape: {raw_df.shape}")
    print(f"  Number of timestamps: {n_timestamps}")
    print(f"  Number of strike columns: {n_strike_cols}")
    print(f"  Total missing IV values: {total_missing}")

    # ------------------------------------------------------------------ STEP 2
    strike_map = extract_strikes(list(iv_surface.columns))
    print(f"\n--- Strike Mapping (sample) ---")
    for col, strike in list(strike_map.items())[:3]:
        print(f"  {col} -> {strike}")
    print(f"  ... ({len(strike_map)} strikes total)")

    # ------------------------------------------------------------------ STEP 3
    iv_surface, strikes, sorted_cols = sort_surface_by_strike(iv_surface, strike_map)
    print(f"\n  Strikes sorted: {strikes.min():.0f} to {strikes.max():.0f}")

    # ------------------------------------------------------------------ STEPS 9-11: Validation
    print("\nRunning validation (random point masking)...")
    random_val = evaluate_masking(iv_surface, strikes)

    print("Running validation (strike-block masking)...")
    strike_val = evaluate_strike_block_masking(iv_surface, strikes)

    print("Running validation (time-block masking)...")
    time_val = evaluate_time_block_masking(iv_surface, strikes)

    validation_report = pd.concat([random_val, strike_val, time_val], ignore_index=True)
    validation_report.to_csv(OUTPUT_VALIDATION_PATH, index=False)
    _print_validation_summary(validation_report)

    # ------------------------------------------------------------------ STEPS 12-13: Final reconstruction & submission
    print("\nRunning final reconstruction on original missing values...")
    missing_mask = iv_surface.isna().to_numpy()
    final_predictions = reconstruct_surface(iv_surface, strikes, missing_mask)

    submission_template = _ensure_submission_template(meta_df, iv_surface, sorted_cols)
    submission = create_submission(
        submission_template, meta_df, iv_surface, sorted_cols, final_predictions
    )
    submission.to_csv(OUTPUT_SUBMISSION_PATH, index=False)

    _save_surface_diagnostic(iv_surface, final_predictions, missing_mask)

    n_predictions = len(submission)
    assert not submission["value"].isna().any(), "Submission contains NaN predictions."

    print("\n--- Missing Values ---")
    print(f"  Original missing cells: {total_missing}")
    print(f"  Predictions generated: {n_predictions}")

    print("\n--- Output Files ---")
    print(f"  {OUTPUT_SUBMISSION_PATH}")
    print(f"  {OUTPUT_VALIDATION_PATH}")

    print("\nPhase 1 pipeline completed successfully.")


if __name__ == "__main__":
    main()
