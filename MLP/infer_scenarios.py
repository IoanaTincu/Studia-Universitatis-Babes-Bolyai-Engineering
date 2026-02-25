from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from model import MLP  # uses your existing class

# ============================================================
# 1) Scenario data (your inputs)
# ============================================================

GOOD_FREQ = np.array([4.0898875, 25.626546, 71.7547, 140.6276], dtype=float)

# (true crack x, damaged frequencies for modes 1..4)
SCENARIOS = [
    (0.034, [4.045295165, 25.41086103, 71.29162699, 139.9644108]),
    (0.288, [4.071814686, 25.60315798, 71.39114897, 140.2604982]),
    (0.338, [4.075531655, 25.56798562, 71.404525, 140.5964223]),
    (0.486, [4.083670228, 25.47336461, 71.75182685, 139.8021504]),
    (0.512, [4.084682696, 25.46802407, 71.74828707, 139.7996931]),
    (0.526, [4.085180188, 25.46705387, 71.73169608, 139.8536260]),
    (0.542, [4.085709196, 25.46757244, 71.70099339, 139.9555079]),
    (0.724, [4.089215845, 25.55702933, 71.26625271, 140.0709586]),
    (0.788, [4.089637779, 25.59325429, 71.40191511, 139.6646287]),
    (0.838, [4.089797979, 25.61236645, 71.56344587, 139.8527608]),
    (0.938, [4.089885384, 25.62609804, 71.74619849, 140.5731103]),
]


# ============================================================
# 2) Matching your training config
# ============================================================

@dataclass
class TrainConfig:
    """
    Must match training-time architecture for inference.
    """
    hidden_layers: tuple[int, ...] = (64,)
    activation: str = "relu"
    device: str | None = None


def transform_subset_with_full_scaler(df_subset, subset_indices, scaler):
    """
    df_subset: DataFrame with subset columns (e.g. 4 modes)
    subset_indices: positions of those modes in full 10-mode layout
    scaler: StandardScaler fitted on full 10-mode DataFrame

    Returns:
        scaled numpy array of subset columns only
    """
    N = len(df_subset)
    full_feature_names = list(scaler.feature_names_in_)  # names used during fitting

    # Create full DataFrame initialized with training means
    X_full = pd.DataFrame(
        np.tile(scaler.mean_, (N, 1)),
        columns=full_feature_names,
    )

    # Insert actual measured subset values into correct columns
    for col, idx in zip(df_subset.columns, subset_indices):
        X_full.iloc[:, idx] = df_subset[col].values

    # Now transform using named DataFrame (no warning)
    X_full_scaled = scaler.transform(X_full)

    # Return only subset columns (same positions)
    return X_full_scaled[:, subset_indices]


# ============================================================
# 3) Indicators (derived from frequencies)
# ============================================================

def compute_delta_f(good_freq: np.ndarray, damaged_freq: np.ndarray) -> np.ndarray:
    """
    Δf = f_healthy - f_damaged (per mode)
    """
    return np.asarray(good_freq, float) - np.asarray(damaged_freq, float)


def compute_rfs(good_freq: np.ndarray, damaged_freq: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    RFS = 1 - f_damaged / f_healthy
    """
    good = np.asarray(good_freq, float)
    bad = np.asarray(damaged_freq, float)
    return 1.0 - (bad / (good + eps))


def compute_dlc_from_rfs(rfs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    DLC_i = RFS_i / max(RFS)   (your simplified DLC definition)
    """
    rfs = np.asarray(rfs, float)
    m = float(np.max(rfs))
    if m <= eps:
        m = eps
    return rfs / m


def compute_fratio_from_fdam(damaged_freq: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Frequency ratio features:
        fratio_mode_i = fdam_mode_i / fdam_mode_1

    fratio_mode_1 will be ~1.0 for every scenario.
    """
    fdam = np.asarray(damaged_freq, float)
    denom = float(fdam[0])
    if abs(denom) <= eps:
        denom = eps
    return fdam / denom


# ============================================================
# 4) Checkpoint loading (your exact approach)
# ============================================================

def load_checkpoint(path: str | Path, input_dim: int, cfg: TrainConfig):
    """
    Load a saved checkpoint that contains:
      - model_state_dict
      - metadata

    Reconstruct the model using input_dim and cfg (hidden_layers, activation).
    """
    path = Path(path)
    payload = torch.load(path, map_location="cpu")

    model = MLP(
        input_dim=input_dim,
        output_dim=1,
        hidden_layers=cfg.hidden_layers,
        activation=cfg.activation,
    )

    model.load_state_dict(payload["model_state_dict"])
    metadata = payload.get("metadata", {})
    return model, metadata


# ============================================================
# 5) Prediction utilities
# ============================================================

@torch.no_grad()
def predict(model: torch.nn.Module, X_scaled: np.ndarray, device: str) -> np.ndarray:
    """
    Predict crack position for a batch.

    X_scaled: shape (N, D)
    Returns: shape (N,)
    """
    model.eval()
    X = torch.tensor(X_scaled, dtype=torch.float32, device=device)
    yhat = model(X).detach().cpu().numpy().reshape(-1)
    return yhat


# ============================================================
# 6) Build scenario dataframe
# ============================================================

def build_scenario_dataframe(good_freq: np.ndarray, scenarios) -> pd.DataFrame:
    """
    Creates a DataFrame with columns:
      x_true,
      fdam_mode1..4,
      deltaf_mode1..4,
      RFS_mode1..4,
      DLC_mode1..4
    """
    rows = []
    good = np.asarray(good_freq, dtype=float)

    for x_true, fdam_list in scenarios:
        fdam = np.asarray(fdam_list, dtype=float)

        if fdam.shape[0] != good.shape[0]:
            raise ValueError(
                f"Scenario has {fdam.shape[0]} modes but GOOD_FREQ has {good.shape[0]} modes."
            )

        dfreq = compute_delta_f(good, fdam)
        rfs = compute_rfs(good, fdam)
        dlc = compute_dlc_from_rfs(rfs)
        fratio = compute_fratio_from_fdam(fdam)  # NEW

        row = {"x_true": float(x_true)}
        for i in range(len(good)):
            row[f"fdam_mode{i + 1}"] = float(fdam[i])
            row[f"fratio_mode{i + 1}"] = float(fratio[i])  # NEW
            row[f"deltaf_mode{i + 1}"] = float(dfreq[i])
            row[f"RFS_mode{i + 1}"] = float(rfs[i])
            row[f"DLC_mode{i + 1}"] = float(dlc[i])

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 7) Run predictions for each representation
# ============================================================

def run_one_representation(
        df: pd.DataFrame,
        rep_name: str,
        model_path: str | Path,
        scaler_path: str | Path,
        feature_cols: list[str],
        cfg: TrainConfig,
) -> tuple[pd.Series, pd.Series, dict]:
    """
    Run predictions for one representation (RFS/DLC/FDAM/DELTAF).

    Returns:
      - predictions (Series)
      - absolute error (Series)
      - summary dict (MAE/RMSE/R2 + metadata)
    """
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Load scaler for this dataset type
    scaler = joblib.load(Path(scaler_path))

    # Prepare subset input (e.g., 4 modes)
    df_subset = df[feature_cols].astype(float)

    subset_indices = [
        int(col.split("mode")[-1]) - 1
        for col in feature_cols
    ]

    X_scaled = transform_subset_with_full_scaler(
        df_subset=df_subset,
        subset_indices=subset_indices,
        scaler=scaler,
    )

    # Print normalized values
    print("\n" + "=" * 70)
    print(f"Representation: {rep_name}")
    print("=" * 70)

    print("\nRaw feature values:")
    print(df_subset.to_string(index=False))

    print("\nScaled (normalized) feature values:")
    scaled_df = pd.DataFrame(
        X_scaled,
        columns=feature_cols,
    )
    print(scaled_df.to_string(index=False))

    # x (target)
    x_raw = df["x_true"].astype(float).values
    print("\nRaw x values:")
    print(x_raw)

    print("\nNote: x was NOT normalized during training (unless you explicitly did so).")
    print("=" * 70)

    # Load model checkpoint (state_dict + metadata)
    model, metadata = load_checkpoint(model_path, input_dim=X_scaled.shape[1], cfg=cfg)
    model.to(device)

    # Predict
    y_pred = predict(model, X_scaled, device=device)

    y_true = df["x_true"].to_numpy(dtype=float)
    abs_err = np.abs(y_pred - y_true)

    # Metrics
    mae_val = float(np.mean(abs_err))
    rmse_val = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_val = float(1.0 - sse / sst) if sst > 0 else float("nan")

    summary = {
        "rep": rep_name,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "n_features": int(len(feature_cols)),
        "features": ",".join(feature_cols),
        "mae": mae_val,
        "rmse": rmse_val,
        "r2": r2_val,
        "metadata": metadata,  # kept for debugging; not all of it will be written to CSV
    }

    return pd.Series(y_pred), pd.Series(abs_err), summary


# ============================================================
# 8) Main entry point
# ============================================================

def main():
    """
    Scenario inference runner (extensible experiment framework).

    Excludes DLC.
    Runs:
      1) Mode 1 only (all included representations)
      2) "Top modes":
           - RFS / FDAM / DELTAF: modes 1..4 using top4_from_feature_analysis.pt
           - FRATIO: modes 2..4 using top3_from_feature_analysis.pt
    """

    # --------------------------------------------------------
    # Which representations to evaluate (DLC excluded)
    # --------------------------------------------------------
    REPS = ("RFS", "FDAM", "DELTAF", "FRATIO")

    # --------------------------------------------------------
    # Model + scaler locations (one place to edit)
    # --------------------------------------------------------
    model_base = {
        "RFS": Path("runs/models/RFS"),
        "FDAM": Path("runs/models/FDAM"),
        "DELTAF": Path("runs/models/DELTAF"),
        "FRATIO": Path("runs/models/FRATIO"),
    }

    scaler_paths = {
        "RFS": Path("../cantilever_one_crack_rfs_combined_split_standardized") / "scaler.joblib",
        "FDAM": Path("../cantilever_one_crack_fdam_combined_split_standardized") / "scaler.joblib",
        "DELTAF": Path("../cantilever_one_crack_deltaf_combined_split_standardized") / "scaler.joblib",
        "FRATIO": Path("../cantilever_one_crack_fratio_combined_split_standardized") / "scaler.joblib",
    }

    # --------------------------------------------------------
    # Feature columns per representation
    # --------------------------------------------------------
    feature_cols = {
        "mode1_only": {
            "RFS": ["RFS_mode1"],
            "FDAM": ["fdam_mode1"],
            "DELTAF": ["deltaf_mode1"],
            "FRATIO": ["fratio_mode1"],
        },
        "top_modes": {
            "RFS": [f"RFS_mode{i}" for i in range(1, 5)],  # 1..4
            "FDAM": [f"fdam_mode{i}" for i in range(1, 5)],  # 1..4
            "DELTAF": [f"deltaf_mode{i}" for i in range(1, 5)],  # 1..4
            "FRATIO": [f"fratio_mode{i}" for i in range(2, 5)],  # 2..4 (top3)
        },
    }

    # --------------------------------------------------------
    # Model checkpoint filenames per experiment + representation
    # (Designed to make it easy to add more experiments later.)
    # --------------------------------------------------------
    def model_variant_for(rep: str, experiment_name: str) -> str:
        """
        Choose checkpoint filename based on experiment and representation.
        """
        if experiment_name == "mode1_only":
            return "best_single_mode.pt"

        if experiment_name == "top_modes":
            # FRATIO uses a different checkpoint because it has 3 inputs (modes 2..4)
            if rep == "FRATIO":
                return "top3_from_feature_analysis.pt"
            return "top4_from_feature_analysis.pt"

        raise ValueError(f"Unknown experiment_name: {experiment_name}")

    # --------------------------------------------------------
    # Define experiments here (extendable list)
    # Add another experiment by appending another dict.
    # --------------------------------------------------------
    EXPERIMENTS = [
        {"name": "mode1_only"},
        {"name": "top_modes"},
    ]

    # --------------------------------------------------------
    # Build scenario dataframe once
    # --------------------------------------------------------
    df = build_scenario_dataframe(GOOD_FREQ, SCENARIOS)

    # Inference config must match training architecture
    cfg = TrainConfig(hidden_layers=(64,), activation="relu", device=None)

    # --------------------------------------------------------
    # Run all experiments
    # --------------------------------------------------------
    out_dir = Path("scenario_predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summary_rows = []

    for exp in EXPERIMENTS:
        exp_name = exp["name"]
        print("\n" + "#" * 80)
        print(f"EXPERIMENT: {exp_name}")
        print("#" * 80)

        # Work on a copy so each experiment writes its own prediction columns cleanly
        df_exp = df.copy()
        summaries = []

        for rep in REPS:
            variant = model_variant_for(rep, exp_name)
            model_path = model_base[rep] / variant

            y_pred, abs_err, summary = run_one_representation(
                df=df_exp,
                rep_name=f"{rep}__{exp_name}",  # tag rep name so printed logs are clear
                model_path=model_path,
                scaler_path=scaler_paths[rep],
                feature_cols=feature_cols[exp_name][rep],
                cfg=cfg,
            )

            # Store predictions/errors with experiment tag
            df_exp[f"x_pred_{rep}__{exp_name}"] = y_pred
            df_exp[f"abs_error_{rep}__{exp_name}"] = abs_err

            # Make summary row easier to read
            summary_row = {
                "experiment": exp_name,
                "rep": rep,
                "model_variant": variant,
                "n_features": summary["n_features"],
                "features": summary["features"],
                "mae": summary["mae"],
                "rmse": summary["rmse"],
                "r2": summary["r2"],
                "model_path": summary["model_path"],
                "scaler_path": summary["scaler_path"],
            }
            summaries.append(summary_row)
            all_summary_rows.append(summary_row)

        # Print experiment summary
        print("\n=== Experiment summary ===")
        for s in summaries:
            print(
                f"{s['rep']:7s} | "
                f"MAE={s['mae']:.6f}  RMSE={s['rmse']:.6f}  R2={s['r2']:.6f} | "
                f"n_features={s['n_features']} | model={Path(s['model_path']).name}"
            )

        # Save per-experiment predictions
        out_csv = out_dir / f"scenario_predictions_{exp_name}.csv"
        df_exp.to_csv(out_csv, index=False, float_format="%.12e")
        print(f"\nSaved predictions to:\n  {out_csv.resolve()}")

    # --------------------------------------------------------
    # Save combined summary across all experiments
    # --------------------------------------------------------
    summary_csv = out_dir / "scenario_summary_all_experiments.csv"
    pd.DataFrame(all_summary_rows).to_csv(summary_csv, index=False, float_format="%.12e")
    print(f"\nSaved combined summary to:\n  {summary_csv.resolve()}")


if __name__ == "__main__":
    main()
