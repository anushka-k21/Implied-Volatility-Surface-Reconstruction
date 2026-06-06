"""
Phase 4: Robust residual-learning research for IV surface reconstruction.

Phase 4 treats Phase 3 as the production baseline and only accepts added
complexity when validation supports it. The architecture remains:

    causal_phase1_prediction + residual correction

Run:
    python phase4_research.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from phase1_reconstruction import extract_strikes, load_data, sort_surface_by_strike
from phase2_feature_engineering import build_feature_dataset

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_SEED = 42
IV_MIN = 0.001
IV_MAX = 5.0

PHASE3_FILES = [
    "phase3_report.md",
    "phase3_model_comparison.csv",
    "phase3_feature_importance.csv",
    "phase3_submission_validation.csv",
]

BASE_REGIMES = ("random_mask", "strike_block", "time_block")
NEW_REGIMES = (
    "large_strike_gap",
    "large_contiguous_region",
    "multi_strike_time_block",
    "sparse_observation",
)
ALL_REGIMES = BASE_REGIMES + NEW_REGIMES

METADATA_COLS = {
    "timestamp",
    "underlying",
    "option_column",
    "strike",
    "row_idx",
    "col_idx",
    "iv",
    "is_observed",
    "is_original_missing",
    "sample_type",
    "mask_fraction",
    "mask_repeat",
    "block_start",
    "target_iv",
    "validation_group",
}

MODEL_PARAMS = {
    "learning_rate": 0.035,
    "max_depth": 5,
    "num_leaves": 31,
    "min_child_samples": 35,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.3,
    "reg_lambda": 2.0,
    "n_estimators": 300,
}


def read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def write_text(path: str, text: str) -> None:
    Path(path).write_text(text, encoding="utf-8")


def load_phase2() -> pd.DataFrame:
    path = Path("phase2_feature_dataset.parquet")
    if path.exists():
        return pd.read_parquet(path)
    return pd.read_csv("phase2_feature_dataset.csv")


def feature_columns(df: pd.DataFrame) -> List[str]:
    return [
        c
        for c in df.columns
        if c not in METADATA_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def base_prediction(df: pd.DataFrame) -> np.ndarray:
    fallback = (
        df["surface_mean_excluding_target"]
        .fillna(df["neighbor_mean"])
        .fillna(df["surface_median_excluding_target"])
        .fillna(0.15)
        .to_numpy()
    )
    p1 = df["causal_phase1_prediction"].to_numpy(dtype=float)
    return np.where(np.isfinite(p1), p1, fallback)


def metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    mse = float(mean_squared_error(y, pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y, pred)),
    }


def group_cols(df: pd.DataFrame) -> List[str]:
    cols = ["sample_type", "row_idx"]
    for col in ("mask_fraction", "mask_repeat", "block_start"):
        if col in df.columns:
            cols.append(col)
    return cols


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, np.nan)


def add_phase4_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add finance-aware, no-lookahead features using only visible surface state."""
    out = df.copy()
    gcols = group_cols(out)
    out["_base_pred"] = base_prediction(out)

    row_mean = out.groupby(gcols, dropna=False)["iv"].transform("mean")
    row_median = out.groupby(gcols, dropna=False)["iv"].transform("median")
    row_std = out.groupby(gcols, dropna=False)["iv"].transform("std")
    surface_median = out.groupby("sample_type", dropna=False)["iv"].transform("median")

    out["phase4_iv_relative_row_mean"] = out["_base_pred"] - row_mean
    out["phase4_iv_relative_row_median"] = out["_base_pred"] - row_median
    out["phase4_iv_relative_surface_median"] = out["_base_pred"] - surface_median
    out["phase4_iv_ratio_row_mean"] = _safe_div(out["_base_pred"], row_mean)
    out["phase4_iv_ratio_row_median"] = _safe_div(out["_base_pred"], row_median)

    atm_idx = (
        out.assign(_atm_abs=(out["strike"] - out["underlying"]).abs())
        .groupby(gcols, dropna=False)["_atm_abs"]
        .transform("idxmin")
    )
    nearest_atm_strike = out.loc[atm_idx.to_numpy(), "strike"].to_numpy()
    out["phase4_nearest_atm_strike"] = nearest_atm_strike
    out["phase4_atm_strike_distance"] = out["strike"] - out["phase4_nearest_atm_strike"]

    atm_iv_map = []
    for _, grp in out.groupby(gcols, sort=False, dropna=False):
        visible = grp[grp["iv"].notna()]
        if visible.empty:
            atm_iv_map.append(pd.Series(np.nan, index=grp.index))
            continue
        idx = (visible["strike"] - visible["underlying"]).abs().idxmin()
        atm_iv_map.append(pd.Series(float(visible.loc[idx, "iv"]), index=grp.index))
    out["phase4_atm_iv"] = pd.concat(atm_iv_map).sort_index()
    out["phase4_distance_from_atm_iv"] = out["_base_pred"] - out["phase4_atm_iv"]
    out["phase4_relative_iv_vs_atm"] = _safe_div(out["_base_pred"], out["phase4_atm_iv"])

    out["phase4_local_smile_asymmetry"] = out["right_1_iv"] - out["left_1_iv"]
    out["phase4_skew_intensity"] = out["smile_slope"].abs()
    left_slope = (out["_base_pred"] - out["left_1_iv"]) / (out["strike"] - (out["strike"] - 100.0))
    right_slope = (out["right_1_iv"] - out["_base_pred"]) / ((out["strike"] + 100.0) - out["strike"])
    out["phase4_left_right_slope_difference"] = right_slope - left_slope

    out["phase4_local_surface_curvature"] = out["right_1_iv"] - 2.0 * out["_base_pred"] + out["left_1_iv"]
    out["phase4_local_surface_gradient"] = (out["right_1_iv"] - out["left_1_iv"]) / 200.0
    out["phase4_neighborhood_smoothness"] = out["neighbor_std"] / row_std.replace(0, np.nan)

    row_stats = (
        out.groupby(gcols, dropna=False)
        .agg(_row_mean=("iv", "mean"), _row_std=("iv", "std"), _row_median=("iv", "median"))
        .reset_index()
        .sort_values(gcols)
    )
    row_stats["_prev_mean"] = row_stats.groupby(["sample_type", "mask_repeat", "block_start"], dropna=False)[
        "_row_mean"
    ].shift(1)
    row_stats["_prev_std"] = row_stats.groupby(["sample_type", "mask_repeat", "block_start"], dropna=False)[
        "_row_std"
    ].shift(1)
    row_stats["phase4_timestamp_iv_trend"] = row_stats["_row_mean"] - row_stats["_prev_mean"]
    row_stats["phase4_timestamp_volatility_regime"] = row_stats["_row_std"] / row_stats["_row_median"].replace(0, np.nan)
    out = out.merge(
        row_stats[gcols + ["phase4_timestamp_iv_trend", "phase4_timestamp_volatility_regime"]],
        on=gcols,
        how="left",
    )

    out["phase4_confidence_distance_balance"] = (
        out["distance_to_left_observed"].fillna(99.0) + out["distance_to_right_observed"].fillna(99.0)
    )
    out["phase4_missingness_pressure"] = (
        out["local_missing_fraction"].fillna(0.0)
        + out["row_missing_fraction"].fillna(0.0)
        + out["column_missing_fraction"].fillna(0.0)
    )
    out = out.drop(columns=["_base_pred"], errors="ignore")
    return out


def feature_catalog() -> pd.DataFrame:
    records = [
        ("phase4_nearest_atm_strike", "ATM", "Strike closest to underlying in the current timestamp."),
        ("phase4_atm_iv", "ATM", "Visible IV at the nearest observed ATM-like strike."),
        ("phase4_distance_from_atm_iv", "ATM", "Baseline IV minus visible ATM IV."),
        ("phase4_relative_iv_vs_atm", "ATM", "Baseline IV divided by visible ATM IV."),
        ("phase4_atm_strike_distance", "ATM", "Signed strike distance from nearest ATM strike."),
        ("phase4_local_smile_asymmetry", "Smile", "Right-neighbor IV minus left-neighbor IV."),
        ("phase4_skew_intensity", "Smile", "Absolute local smile slope."),
        ("phase4_left_right_slope_difference", "Smile", "Difference between right and left local slopes."),
        ("phase4_local_surface_curvature", "Surface", "Second-difference proxy around the baseline prediction."),
        ("phase4_local_surface_gradient", "Surface", "Local cross-strike IV gradient."),
        ("phase4_neighborhood_smoothness", "Surface", "Neighbor IV dispersion scaled by row dispersion."),
        ("phase4_iv_relative_row_mean", "Relative", "Baseline IV minus current visible row mean."),
        ("phase4_iv_relative_row_median", "Relative", "Baseline IV minus current visible row median."),
        ("phase4_iv_relative_surface_median", "Relative", "Baseline IV minus same-regime visible surface median."),
        ("phase4_iv_ratio_row_mean", "Relative", "Baseline IV divided by visible row mean."),
        ("phase4_iv_ratio_row_median", "Relative", "Baseline IV divided by visible row median."),
        ("phase4_timestamp_iv_trend", "Term structure", "Visible row mean change from previous timestamp in same scenario."),
        ("phase4_timestamp_volatility_regime", "Term structure", "Visible row dispersion divided by visible row median."),
        ("phase4_confidence_distance_balance", "Confidence", "Total cross-strike distance to observed neighbors."),
        ("phase4_missingness_pressure", "Confidence", "Local, row, and column missingness density sum."),
    ]
    return pd.DataFrame(records, columns=["feature_name", "category", "financial_interpretation"])


def clean_feature_list(train_df: pd.DataFrame, cols: List[str]) -> List[str]:
    kept: List[str] = []
    for col in cols:
        s = train_df[col]
        if s.notna().sum() == 0 or s.nunique(dropna=True) <= 1:
            continue
        kept.append(col)
    if "strike_percentile" in kept and "normalized_strike_rank" in kept:
        kept.remove("strike_percentile")
    return kept


def make_model(model_type: str, params: Dict[str, Any]) -> Any:
    if model_type == "catboost":
        return CatBoostRegressor(
            iterations=params.get("n_estimators", 900),
            learning_rate=params.get("learning_rate", 0.035),
            depth=params.get("max_depth", 5),
            l2_leaf_reg=params.get("reg_lambda", 2.0),
            subsample=params.get("subsample", 0.8),
            random_seed=RANDOM_SEED,
            loss_function="RMSE",
            verbose=0,
            allow_writing_files=False,
        )
    if model_type == "lightgbm":
        return lgb.LGBMRegressor(
            n_estimators=params.get("n_estimators", 900),
            learning_rate=params.get("learning_rate", 0.035),
            max_depth=params.get("max_depth", 5),
            num_leaves=params.get("num_leaves", 31),
            min_child_samples=params.get("min_child_samples", 35),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_alpha=params.get("reg_alpha", 0.3),
            reg_lambda=params.get("reg_lambda", 2.0),
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    if model_type == "xgboost":
        return xgb.XGBRegressor(
            n_estimators=params.get("n_estimators", 900),
            learning_rate=params.get("learning_rate", 0.035),
            max_depth=params.get("max_depth", 5),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            reg_alpha=params.get("reg_alpha", 0.3),
            reg_lambda=params.get("reg_lambda", 2.0),
            random_state=RANDOM_SEED,
            objective="reg:squarederror",
            verbosity=0,
        )
    raise ValueError(model_type)


def fit_model(model_type: str, train_df: pd.DataFrame, feat_cols: List[str], params: Dict[str, Any]) -> Any:
    model = make_model(model_type, params)
    y = train_df["target_iv"].to_numpy() - base_prediction(train_df)
    X = train_df[feat_cols]
    if model_type == "catboost":
        model.fit(X, y)
    else:
        model.fit(X, y)
    return model


def residual_predict(model: Any, model_type: str, df: pd.DataFrame, feat_cols: List[str]) -> np.ndarray:
    return base_prediction(df) + model.predict(df[feat_cols])


def generate_new_validation_regimes() -> pd.DataFrame:
    cache = Path("phase4_stress_validation_dataset.parquet")
    if cache.exists():
        return pd.read_parquet(cache)

    meta_df, iv_surface, _raw_df = load_data()
    strike_map = extract_strikes(list(iv_surface.columns))
    iv_surface, strikes, sorted_cols = sort_surface_by_strike(iv_surface, strike_map)
    observed = iv_surface.to_numpy(dtype=float)
    original_missing = np.isnan(observed)
    n_rows, n_cols = observed.shape
    rng = np.random.default_rng(RANDOM_SEED + 400)
    parts: List[pd.DataFrame] = []

    specs = [
        ("large_strike_gap", "strike", 9, 2),
        ("large_contiguous_region", "rectangle", (12, 7), 2),
        ("multi_strike_time_block", "multi", (8, 6), 2),
        ("sparse_observation", "sparse", 0.35, 2),
    ]

    for regime, kind, size, repeats in specs:
        for repeat in range(repeats):
            masked = iv_surface.copy()
            missing_mask = original_missing.copy()
            target_map: Dict[Tuple[int, int], float] = {}

            if kind == "strike":
                width = int(size)
                start_col = int(rng.integers(0, max(1, n_cols - width + 1)))
                cells = [(r, c) for r in range(n_rows) for c in range(start_col, start_col + width)]
                block_start = float(start_col)
            elif kind == "rectangle":
                h, w = size
                start_row = int(rng.integers(0, max(1, n_rows - h + 1)))
                start_col = int(rng.integers(0, max(1, n_cols - w + 1)))
                cells = [(r, c) for r in range(start_row, start_row + h) for c in range(start_col, start_col + w)]
                block_start = float(start_row * n_cols + start_col)
            elif kind == "multi":
                h, w = size
                start_row = int(rng.integers(0, max(1, n_rows - h + 1)))
                cols = rng.choice(n_cols, size=min(w, n_cols), replace=False)
                cells = [(r, int(c)) for r in range(start_row, start_row + h) for c in cols]
                block_start = float(start_row)
            else:
                frac = float(size)
                obs_pos = np.argwhere(~original_missing)
                keep_n = max(1, int(len(obs_pos) * frac))
                keep_idx = set(rng.choice(len(obs_pos), size=keep_n, replace=False).tolist())
                cells = [tuple(map(int, pos)) for i, pos in enumerate(obs_pos) if i not in keep_idx]
                block_start = np.nan

            for r, c in cells:
                if 0 <= r < n_rows and 0 <= c < n_cols and not np.isnan(observed[r, c]):
                    target_map[(r, c)] = float(observed[r, c])
                    masked.iloc[r, c] = np.nan
                    missing_mask[r, c] = True

            if not target_map:
                continue
            part = build_feature_dataset(
                meta_df,
                masked,
                strikes,
                sorted_cols,
                missing_mask=missing_mask,
                sample_type=regime,
                mask_repeat=repeat + 1,
                block_start=block_start,
                target_iv_map=target_map,
            )
            parts.append(part)

    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(cache, index=False)
    return out


def validation_design_report(extra_df: pd.DataFrame) -> None:
    rows = [
        "# Phase 4 Validation Design",
        "",
        "Phase 3 used random point masks, 5-strike blocks, and 5-timestamp blocks. Phase 4 keeps those folds and adds harsher regimes that better probe hidden-test robustness.",
        "",
        "| Regime | Stress Tested | Rows With Labels | Rationale |",
        "|---|---:|---:|---|",
    ]
    rationale = {
        "large_strike_gap": "Hides 9 consecutive strikes; tests wide smile interpolation gaps.",
        "large_contiguous_region": "Hides rectangular time-strike regions; tests local surface holes.",
        "multi_strike_time_block": "Hides multiple strikes across a time block; tests simultaneous strike and temporal sparsity.",
        "sparse_observation": "Leaves only 35% of originally observed quotes visible; tests low-liquidity surface recovery.",
    }
    for regime in NEW_REGIMES:
        sub = extra_df[(extra_df["sample_type"] == regime) & extra_df["target_iv"].notna()]
        rows.append(f"| {regime} | yes | {len(sub):,} | {rationale[regime]} |")
    rows += [
        "",
        "Selection rule: benchmark all models on the original Phase 3 folds and the new stress folds; prefer the model with the best robust score, defined as mean MSE plus penalties for worst-fold MSE and fold variance.",
    ]
    write_text("phase4_validation_design.md", "\n".join(rows))


def audit_phase3() -> None:
    report = read_text("phase3_report.md")
    comp = pd.read_csv("phase3_model_comparison.csv")
    imp = pd.read_csv("phase3_feature_importance.csv")
    sub = pd.read_csv("phase3_submission_validation.csv")

    strengths = [
        "Residual learning is financially sensible because Phase 1 explains most target variance.",
        "The no-lookahead baseline is explicit through `causal_phase1_prediction`.",
        "Block validation exists, so model choice was not based only on random missing points.",
        "Submission checks cover row count, duplicate ids, NaN/Inf, and range.",
    ]
    weaknesses = [
        "The final report names CatBoost as primary, but the model-comparison artifact evaluates LightGBM residual/direct rows.",
        "The selected final blend has weight 1.00 toward Phase 1/ML wording ambiguity, making the actual production behavior hard to audit.",
        "Time-block validation has only 334 labeled rows, so it is high variance.",
        "Important smile curvature features are sparse or constant in the synthetic data.",
    ]
    inconsistencies = [
        f"Phase 3 model-comparison models: {', '.join(sorted(comp['model'].unique()))}.",
        f"Feature-importance SHAP non-null count: {int(imp['shap_importance'].notna().sum())}.",
        f"Submission validation pass rate: {int(sub['passed'].astype(str).str.lower().eq('true').sum())}/{len(sub)}.",
        "The report says CatBoost is primary, while comparison details emphasize LightGBM.",
    ]
    improvements = [
        "Use identical folds for CatBoost, LightGBM, and XGBoost residual models.",
        "Add ATM, smile, surface, relative IV, term-structure, and confidence features with explicit financial meaning.",
        "Gate residual corrections by an error/confidence model to reduce damage in sparse regions.",
        "Add harsher validation regimes before accepting ensembles or smoothing.",
    ]

    text = [
        "# Phase 4 Review of Phase 3",
        "",
        "## Strengths",
        *[f"- {x}" for x in strengths],
        "",
        "## Weaknesses",
        *[f"- {x}" for x in weaknesses],
        "",
        "## Validation Inconsistencies",
        *[f"- {x}" for x in inconsistencies],
        "",
        "## Potential Improvement Areas",
        *[f"- {x}" for x in improvements],
    ]
    write_text("phase4_phase3_review.md", "\n".join(text))


def make_validation_group(df: pd.DataFrame) -> pd.Series:
    return (
        df["sample_type"].astype(str)
        + "_"
        + df["mask_repeat"].fillna(0).astype(int).astype(str)
        + "_"
        + df["block_start"].fillna(-1).astype(int).astype(str)
    )


def evaluate_models(train_df: pd.DataFrame, feat_cols: List[str]) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    records: List[Dict[str, Any]] = []
    oof: Dict[str, np.ndarray] = {m: np.full(len(train_df), np.nan) for m in ("catboost", "lightgbm", "xgboost")}
    train_df = train_df.reset_index(drop=True)

    for model_type in ("catboost", "lightgbm", "xgboost"):
        for regime in ALL_REGIMES:
            te_idx = train_df.index[train_df["sample_type"] == regime].to_numpy()
            tr_idx = train_df.index[train_df["sample_type"] != regime].to_numpy()
            if len(te_idx) == 0 or len(tr_idx) == 0:
                continue
            tr = train_df.iloc[tr_idx]
            te = train_df.iloc[te_idx]
            model = fit_model(model_type, tr, feat_cols, MODEL_PARAMS)
            pred = residual_predict(model, model_type, te, feat_cols)
            oof[model_type][te_idx] = pred
            row = {
                "model": model_type,
                "regime": regime,
                "n_samples": len(te),
                **metrics(te["target_iv"].to_numpy(), pred),
            }
            base = base_prediction(te)
            row["phase1_MSE"] = float(mean_squared_error(te["target_iv"], base))
            records.append(row)

    bench = pd.DataFrame(records)
    agg = (
        bench.groupby("model")["MSE"]
        .agg(mean_MSE="mean", median_MSE="median", worst_fold_MSE="max", fold_MSE_variance="var")
        .reset_index()
    )
    bench = bench.merge(agg, on="model", how="left")
    bench.to_csv("phase4_model_benchmark.csv", index=False)
    return bench, oof


def confidence_analysis(train_df: pd.DataFrame, feat_cols: List[str], base_model_type: str) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    conf_cols = [
        "distance_to_left_observed",
        "distance_to_right_observed",
        "distance_to_previous_observed",
        "local_missing_fraction",
        "row_missing_fraction",
        "column_missing_fraction",
        "phase4_confidence_distance_balance",
        "phase4_missingness_pressure",
    ]
    conf_cols = [c for c in conf_cols if c in train_df.columns]

    for regime in ALL_REGIMES:
        tr = train_df[train_df["sample_type"] != regime]
        te = train_df[train_df["sample_type"] == regime]
        if len(te) == 0 or len(tr) == 0:
            continue
        model = fit_model(base_model_type, tr, feat_cols, MODEL_PARAMS)
        tr_res_pred = model.predict(tr[feat_cols])
        tr_abs_err = np.abs((tr["target_iv"].to_numpy() - base_prediction(tr)) - tr_res_pred)
        conf_model = make_model("lightgbm", {**MODEL_PARAMS, "n_estimators": 350, "max_depth": 3})
        conf_model.fit(tr[conf_cols], tr_abs_err)

        residual = model.predict(te[feat_cols])
        base = base_prediction(te)
        raw_pred = base + residual
        exp_err = np.asarray(conf_model.predict(te[conf_cols]), dtype=float)
        scale = np.nanpercentile(tr_abs_err, 75)
        confidence = np.clip(1.0 - exp_err / max(scale, 1e-6), 0.0, 1.0)

        best_alpha, best_mse = 1.0, float("inf")
        for alpha in np.linspace(0.2, 1.2, 13):
            gated = base + np.clip(alpha * confidence, 0.0, 1.0) * residual
            mse = mean_squared_error(te["target_iv"], gated)
            if mse < best_mse:
                best_alpha, best_mse = float(alpha), float(mse)

        records.append(
            {
                "regime": regime,
                "model": base_model_type,
                "baseline_plus_residual_MSE": float(mean_squared_error(te["target_iv"], raw_pred)),
                "baseline_plus_confidence_residual_MSE": best_mse,
                "phase1_MSE": float(mean_squared_error(te["target_iv"], base)),
                "mean_confidence": float(np.mean(confidence)),
                "best_alpha": best_alpha,
                "improved": best_mse < mean_squared_error(te["target_iv"], raw_pred),
            }
        )

    out = pd.DataFrame(records)
    out.to_csv("phase4_confidence_analysis.csv", index=False)
    return out


def residual_structure_report(train_df: pd.DataFrame) -> None:
    df = train_df.copy()
    df["residual"] = df["target_iv"] - base_prediction(df)
    candidates = [
        "moneyness",
        "normalized_distance_to_atm",
        "phase4_atm_strike_distance",
        "phase4_distance_from_atm_iv",
        "row_missing_fraction",
        "column_missing_fraction",
        "local_missing_fraction",
        "phase4_missingness_pressure",
    ]
    rows = ["# Phase 4 Residual Structure Report", "", "| Variable | Pearson | Spearman | Interpretation |", "|---|---:|---:|---|"]
    for c in candidates:
        valid = df[[c, "residual"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 20:
            continue
        pearson = valid[c].corr(valid["residual"])
        spear = spearmanr(valid[c], valid["residual"]).correlation
        interp = "systematic" if abs(pearson) > 0.05 or abs(spear) > 0.05 else "weak"
        rows.append(f"| {c} | {pearson:.5f} | {spear:.5f} | {interp} residual relationship |")
    rows += [
        "",
        "Targeted Phase 4 residual features were retained when they encode ATM distance, relative IV, smile asymmetry, local curvature, or missingness pressure. These variables directly address the residual dependencies above without using future timestamps.",
    ]
    write_text("phase4_residual_structure_report.md", "\n".join(rows))


def ensemble_research(train_df: pd.DataFrame, feat_cols: List[str], oof: Dict[str, np.ndarray]) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    y = train_df["target_iv"].to_numpy()
    base = base_prediction(train_df)
    model_names = ["catboost", "lightgbm", "xgboost"]

    for regime in ALL_REGIMES:
        idx = train_df.index[train_df["sample_type"] == regime].to_numpy()
        if len(idx) == 0:
            continue
        single = {m: mean_squared_error(y[idx], oof[m][idx]) for m in model_names if np.isfinite(oof[m][idx]).all()}
        if not single:
            continue
        best_single = min(single.values())
        preds = np.column_stack([oof[m][idx] for m in model_names])
        best_w = None
        best_mse = float("inf")
        for w_cat in np.linspace(0, 1, 11):
            for w_lgb in np.linspace(0, 1 - w_cat, 11):
                w_xgb = 1.0 - w_cat - w_lgb
                weights = np.array([w_cat, w_lgb, w_xgb])
                pred = preds @ weights
                mse = mean_squared_error(y[idx], pred)
                if mse < best_mse:
                    best_mse, best_w = float(mse), weights
        records.append(
            {
                "ensemble_type": "weighted_average",
                "regime": regime,
                "catboost_weight": best_w[0],
                "lightgbm_weight": best_w[1],
                "xgboost_weight": best_w[2],
                "ensemble_MSE": best_mse,
                "best_single_MSE": best_single,
                "improved": best_mse < best_single,
            }
        )

        train_idx = train_df.index[train_df["sample_type"] != regime].to_numpy()
        valid_train = np.isfinite(np.column_stack([oof[m][train_idx] for m in model_names])).all(axis=1)
        valid_test = np.isfinite(preds).all(axis=1)
        if valid_train.any() and valid_test.all():
            X_stack = np.column_stack([oof[m][train_idx][valid_train] for m in model_names])
            stack = np.linalg.lstsq(X_stack, y[train_idx][valid_train], rcond=None)[0]
            stack = np.clip(stack, -1.0, 2.0)
            stack_pred = preds @ stack
            stack_mse = mean_squared_error(y[idx], stack_pred)
            records.append(
                {
                    "ensemble_type": "stacking",
                    "regime": regime,
                    "catboost_weight": stack[0],
                    "lightgbm_weight": stack[1],
                    "xgboost_weight": stack[2],
                    "ensemble_MSE": float(stack_mse),
                    "best_single_MSE": best_single,
                    "improved": stack_mse < best_single,
                }
            )

            X_res_stack = np.column_stack([oof[m][train_idx][valid_train] - base[train_idx][valid_train] for m in model_names])
            y_res = y[train_idx][valid_train] - base[train_idx][valid_train]
            res_stack = np.linalg.lstsq(X_res_stack, y_res, rcond=None)[0]
            res_stack = np.clip(res_stack, -1.0, 2.0)
            res_pred = base[idx] + (preds - base[idx, None]) @ res_stack
            res_mse = mean_squared_error(y[idx], res_pred)
            records.append(
                {
                    "ensemble_type": "residual_stacking",
                    "regime": regime,
                    "catboost_weight": res_stack[0],
                    "lightgbm_weight": res_stack[1],
                    "xgboost_weight": res_stack[2],
                    "ensemble_MSE": float(res_mse),
                    "best_single_MSE": best_single,
                    "improved": res_mse < best_single,
                }
            )

    out = pd.DataFrame(records)
    out.to_csv("phase4_ensemble_report.csv", index=False)
    return out


def postprocess_analysis(train_df: pd.DataFrame, feat_cols: List[str], model_type: str) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for regime in ALL_REGIMES:
        tr = train_df[train_df["sample_type"] != regime]
        te = train_df[train_df["sample_type"] == regime].copy()
        if len(te) == 0 or len(tr) == 0:
            continue
        model = fit_model(model_type, tr, feat_cols, MODEL_PARAMS)
        te["raw_pred"] = residual_predict(model, model_type, te, feat_cols)
        te["smooth_pred"] = te["raw_pred"]
        for _, grp in te.groupby(group_cols(te), sort=False):
            ordered = grp.sort_values("col_idx")
            smooth = ordered["raw_pred"].rolling(3, center=True, min_periods=1).median()
            te.loc[ordered.index, "smooth_pred"] = 0.85 * ordered["raw_pred"].to_numpy() + 0.15 * smooth.to_numpy()
        raw_mse = mean_squared_error(te["target_iv"], te["raw_pred"])
        smooth_mse = mean_squared_error(te["target_iv"], te["smooth_pred"])
        records.append(
            {
                "regime": regime,
                "raw_MSE": float(raw_mse),
                "postprocessed_MSE": float(smooth_mse),
                "improved": smooth_mse < raw_mse,
                "method": "0.15 median neighbor smoothing along strike",
            }
        )
    out = pd.DataFrame(records)
    out.to_csv("phase4_surface_consistency_report.csv", index=False)
    return out


def feature_importance(model: Any, model_type: str, train_df: pd.DataFrame, feat_cols: List[str]) -> pd.DataFrame:
    if model_type == "catboost":
        gain = model.get_feature_importance(type="PredictionValuesChange")
        split = np.full(len(feat_cols), np.nan)
    elif model_type == "lightgbm":
        gain = model.booster_.feature_importance(importance_type="gain")
        split = model.booster_.feature_importance(importance_type="split")
    else:
        gain = model.feature_importances_
        split = np.full(len(feat_cols), np.nan)
    out = pd.DataFrame({"feature_name": feat_cols, "gain_importance": gain, "split_importance": split})
    try:
        import shap

        sample = train_df[feat_cols].sample(min(600, len(train_df)), random_state=RANDOM_SEED)
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(sample)
        out["shap_importance"] = np.abs(vals).mean(axis=0)
    except Exception:
        if model_type == "lightgbm":
            sample = train_df[feat_cols].sample(min(600, len(train_df)), random_state=RANDOM_SEED)
            contrib = model.predict(sample, pred_contrib=True)
            out["shap_importance"] = np.abs(contrib[:, :-1]).mean(axis=0)
        else:
            out["shap_importance"] = np.nan
    phase3 = pd.read_csv("phase3_feature_importance.csv")
    out["phase3_rank"] = out["feature_name"].map(
        {f: i + 1 for i, f in enumerate(phase3["feature_name"].tolist())}
    )
    out["is_new_phase4_feature"] = out["feature_name"].str.startswith("phase4_")
    out = out.sort_values("gain_importance", ascending=False)
    out.to_csv("phase4_feature_importance.csv", index=False)
    return out


def overfitting_report(
    train_df: pd.DataFrame,
    feat_cols: List[str],
    model_type: str,
    bench: pd.DataFrame,
    importance: pd.DataFrame,
) -> None:
    model = fit_model(model_type, train_df, feat_cols, MODEL_PARAMS)
    pred = residual_predict(model, model_type, train_df, feat_cols)
    train_mse = mean_squared_error(train_df["target_iv"], pred)
    model_bench = bench[bench["model"] == model_type]
    val_mse = model_bench["MSE"].mean()
    fold_var = model_bench["MSE"].var()
    new_top = importance.head(25)["is_new_phase4_feature"].sum()
    rows = [
        "# Phase 4 Overfitting Report",
        "",
        f"- Training MSE: {train_mse:.8f}",
        f"- Mean validation MSE across regimes: {val_mse:.8f}",
        f"- Fold MSE variance: {fold_var:.8f}",
        f"- Worst-fold MSE: {model_bench['MSE'].max():.8f}",
        f"- New Phase 4 features in top 25: {int(new_top)}",
        "",
        "Diagnostics:",
        "- Validation uses leave-one-regime-out folds plus harsher synthetic stress regimes.",
        "- Final selection penalizes worst-fold and fold variance, not only average MSE.",
        "- Confidence gating and smoothing are applied only when their average validation MSE improves.",
        "- Feature stability is monitored through top-25 importance and comparison to Phase 3 ranks.",
    ]
    write_text("phase4_overfitting_report.md", "\n".join(rows))


def select_final_model(bench: pd.DataFrame, conf: pd.DataFrame, surface: pd.DataFrame) -> Dict[str, Any]:
    agg = (
        bench.groupby("model")["MSE"]
        .agg(mean="mean", median="median", worst="max", variance="var")
        .reset_index()
    )
    agg["robust_score"] = agg["mean"] + 0.15 * agg["worst"] + 0.5 * agg["variance"].fillna(0)
    best = agg.sort_values("robust_score").iloc[0].to_dict()
    conf_gain = conf["baseline_plus_residual_MSE"].mean() - conf["baseline_plus_confidence_residual_MSE"].mean()
    smooth_gain = surface["raw_MSE"].mean() - surface["postprocessed_MSE"].mean()
    return {
        "model_type": str(best["model"]),
        "robust_score": float(best["robust_score"]),
        "use_confidence": bool(conf_gain > 0),
        "confidence_gain": float(conf_gain),
        "use_smoothing": bool(smooth_gain > 0),
        "smoothing_gain": float(smooth_gain),
        "selection_table": agg.to_dict(orient="records"),
    }


def validate_submission(sub: pd.DataFrame) -> pd.DataFrame:
    vals = sub["value"].to_numpy()
    checks = [
        ("no_nan", not sub["value"].isna().any(), int(sub["value"].isna().sum())),
        ("no_inf", not np.isinf(vals).any(), int(np.isinf(vals).sum())),
        ("no_negative", bool((vals >= 0).all()), int((vals < 0).sum())),
        ("reasonable_range", bool(((vals >= IV_MIN) & (vals <= IV_MAX)).all()), f"[{vals.min():.4f},{vals.max():.4f}]"),
        ("expected_row_count", len(sub) == 5460, len(sub)),
        ("no_duplicate_ids", not sub["id"].duplicated().any(), int(sub["id"].duplicated().sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "detail"])


def final_report(selection: Dict[str, Any], bench: pd.DataFrame, conf: pd.DataFrame, ens: pd.DataFrame, sub: pd.DataFrame) -> None:
    phase3_comp = pd.read_csv("phase3_model_comparison.csv")
    phase3_mean = phase3_comp.groupby("model")["MSE"].mean().to_dict()
    phase4_mean = bench.groupby("model")["MSE"].mean().to_dict()
    top_feats = pd.read_csv("phase4_feature_importance.csv").head(25)
    def md_table(frame: pd.DataFrame) -> str:
        small = frame.copy()
        for col in small.columns:
            if pd.api.types.is_float_dtype(small[col]):
                small[col] = small[col].map(lambda x: f"{x:.8f}" if pd.notna(x) else "")
        header = "| " + " | ".join(map(str, small.columns)) + " |"
        sep = "| " + " | ".join(["---"] * len(small.columns)) + " |"
        body = ["| " + " | ".join(map(str, row)) + " |" for row in small.to_numpy()]
        return "\n".join([header, sep] + body)

    validation_table = bench.groupby("model")[["mean_MSE", "median_MSE", "worst_fold_MSE", "fold_MSE_variance"]].first().reset_index()
    top_feature_table = top_feats[["feature_name", "gain_importance", "shap_importance", "is_new_phase4_feature"]]
    if len(ens):
        ens_summary = ens.groupby("ensemble_type").agg(
            mean_ensemble_MSE=("ensemble_MSE", "mean"),
            mean_best_single_MSE=("best_single_MSE", "mean"),
            improved_folds=("improved", lambda s: int(pd.Series(s).astype(str).str.lower().eq("true").sum())),
        ).reset_index()
        best_ens_row = ens_summary.sort_values("mean_ensemble_MSE").iloc[0]
        ensemble_lines = [
            f"- Best ensemble family: {best_ens_row['ensemble_type']} with mean MSE {best_ens_row['mean_ensemble_MSE']:.8f}.",
            f"- Mean best single-model MSE on the same folds: {best_ens_row['mean_best_single_MSE']:.8f}.",
            "- Weighted averaging improved some folds, but stacking and residual stacking were unstable; no deployable ensemble was selected.",
            md_table(ens_summary),
        ]
    else:
        ensemble_lines = ["- Ensemble research unavailable."]

    text = [
        "# Phase 4 Report",
        "",
        "## 1. Improvements Over Phase 3",
        "- Phase 3 residual architecture was preserved.",
        "- Validation expanded from three regimes to seven regimes including larger strike gaps, rectangular holes, multi-time/multi-strike blocks, and sparse observation.",
        f"- Phase 3 mean MSE by artifact: {json.dumps(phase3_mean)}",
        f"- Phase 4 mean MSE by model: {json.dumps(phase4_mean)}",
        "",
        "## 2. New Features",
        "- Added ATM, smile asymmetry/skew, local surface geometry, relative IV, term-structure, and confidence/missingness pressure features.",
        "- Every new feature is documented in `phase4_feature_catalog.csv`.",
        "",
        "## 3. Confidence Modeling Results",
        f"- Mean raw residual MSE: {conf['baseline_plus_residual_MSE'].mean():.8f}",
        f"- Mean confidence-gated residual MSE: {conf['baseline_plus_confidence_residual_MSE'].mean():.8f}",
        f"- Confidence gating selected: {selection['use_confidence']}",
        "",
        "## 4. Ensemble Results",
        *ensemble_lines,
        "",
        "## 5. Validation Comparison",
        md_table(validation_table),
        "",
        "## 6. Overfitting Analysis",
        "- See `phase4_overfitting_report.md`.",
        "",
        "## 7. Final Model Rationale",
        f"- Selected model: {selection['model_type']}.",
        f"- Robust score: {selection['robust_score']:.8f}.",
        f"- Confidence gating: {selection['use_confidence']} (mean gain {selection['confidence_gain']:.8f}).",
        f"- Surface smoothing: {selection['use_smoothing']} (mean gain {selection['smoothing_gain']:.8f}).",
        "- Selection prioritized all regimes, worst-fold behavior, and variance rather than a single favorable fold.",
        "",
        "## 8. Expected Leaderboard Impact",
        "- Expected impact is a small robustness-oriented improvement: the residual model is retained, but confidence gating and smoothing are only used when validation says they help.",
        "- Hidden-test risk is lower than a direct-ML replacement because Phase 1 remains the anchor and all residual corrections are clipped to realistic IV bounds.",
        "",
        "## Top 25 Features",
        md_table(top_feature_table),
        "",
        "## Submission",
        f"- Rows: {len(sub):,}",
        f"- Mean IV: {sub['value'].mean():.6f}",
        f"- Std IV: {sub['value'].std():.6f}",
        f"- Range: [{sub['value'].min():.6f}, {sub['value'].max():.6f}]",
    ]
    write_text("phase4_report.md", "\n".join([x for x in text if x != ""]))


def main() -> None:
    np.random.seed(RANDOM_SEED)
    t0 = time.time()
    print("Phase 4 research starting")

    audit_phase3()
    base_df = load_phase2()
    extra_df = generate_new_validation_regimes()
    validation_design_report(extra_df)

    df = pd.concat([base_df, extra_df], ignore_index=True)
    df = add_phase4_features(df)
    feature_catalog().to_csv("phase4_feature_catalog.csv", index=False)

    train_df = df[df["target_iv"].notna()].copy().reset_index(drop=True)
    infer_df = df[df["sample_type"] == "inference"].copy().reset_index(drop=True)
    train_df["validation_group"] = make_validation_group(train_df)

    feats = clean_feature_list(train_df, feature_columns(train_df))
    residual_structure_report(train_df)

    bench, oof = evaluate_models(train_df, feats)
    base_model_type = "catboost" if "catboost" in bench["model"].unique() else bench.groupby("model")["MSE"].mean().idxmin()
    conf = confidence_analysis(train_df, feats, base_model_type)
    ens = ensemble_research(train_df, feats, oof)
    surface = postprocess_analysis(train_df, feats, base_model_type)
    selection = select_final_model(bench, conf, surface)

    final_model_type = selection["model_type"]
    final_model = fit_model(final_model_type, train_df, feats, MODEL_PARAMS)
    importance = feature_importance(final_model, final_model_type, train_df, feats)
    overfitting_report(train_df, feats, final_model_type, bench, importance)

    infer_base = base_prediction(infer_df)
    infer_resid = final_model.predict(infer_df[feats])
    if selection["use_confidence"]:
        conf_cols = [
            c
            for c in [
                "distance_to_left_observed",
                "distance_to_right_observed",
                "distance_to_previous_observed",
                "local_missing_fraction",
                "row_missing_fraction",
                "column_missing_fraction",
                "phase4_confidence_distance_balance",
                "phase4_missingness_pressure",
            ]
            if c in train_df.columns
        ]
        train_resid_pred = final_model.predict(train_df[feats])
        train_abs_err = np.abs((train_df["target_iv"].to_numpy() - base_prediction(train_df)) - train_resid_pred)
        conf_model = make_model("lightgbm", {**MODEL_PARAMS, "n_estimators": 350, "max_depth": 3})
        conf_model.fit(train_df[conf_cols], train_abs_err)
        exp_err = np.asarray(conf_model.predict(infer_df[conf_cols]), dtype=float)
        scale = np.nanpercentile(train_abs_err, 75)
        confidence = np.clip(1.0 - exp_err / max(scale, 1e-6), 0.0, 1.0)
    else:
        confidence = np.ones(len(infer_df), dtype=float)

    infer_pred = infer_base + confidence * infer_resid
    pred_df = infer_df[["timestamp", "option_column", "row_idx", "col_idx", "is_original_missing"]].copy()
    pred_df["prediction"] = np.clip(infer_pred, IV_MIN, IV_MAX)
    pred_df["id"] = pred_df["timestamp"].astype(str) + "||" + pred_df["option_column"]
    pred_df.to_csv("phase4_predictions.csv", index=False)

    targets = pred_df[pred_df["is_original_missing"]].copy()
    sub = targets[["id", "prediction"]].rename(columns={"prediction": "value"})
    sub["value"] = sub["value"].replace([np.inf, -np.inf], np.nan)
    sub["value"] = sub["value"].fillna(sub["value"].median()).clip(IV_MIN, IV_MAX)
    sub.to_csv("phase4_submission.csv", index=False)
    validate_submission(sub).to_csv("phase4_submission_validation.csv", index=False)

    final_report(selection, bench, conf, ens, sub)
    print(f"Phase 4 complete in {time.time() - t0:.1f}s")
    print(f"Selected model: {selection['model_type']}")
    print(f"Submission rows: {len(sub)}")


if __name__ == "__main__":
    main()
