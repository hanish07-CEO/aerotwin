"""AeroTwin Role A - Physics Core (PINN) CLI and Role A Integration Entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from evaluation.compare_models import compare_all_models
from evaluation.residual_analysis import analyze_pde_residuals
from models.deepxde_model import DeepXDEThermalPINN
from models.inverse_pinn import InverseThermalPINN
from models.mlp_model import ThermalMLP, load_pytorch_model
from models.pinn_model import ThermalPINN
from training.optimize import run_hyperparameter_experiments
from training.train_deepxde import train_deepxde_pinn
from training.train_inverse import (
    run_inverse_noise_and_seed_experiments,
    train_inverse_pinn,
)
from training.train_mlp import train_baseline_mlp
from training.train_pinn import train_custom_pinn
from utils.config import AeroTwinConfig, get_default_config
from utils.data_loader import (
    load_collocation_csv,
    load_reference_solution,
    load_sensor_csv,
    prepare_and_save_datasets,
)
from utils.reproducibility import describe_device, get_device, set_seed
from visualization.heatmaps import (
    plot_actual_vs_predicted,
    plot_pde_residual_heatmap,
    plot_prediction_error_heatmap,
    plot_temperature_timesteps,
)
from visualization.loss_plots import (
    plot_alpha_convergence,
    plot_data_vs_physics_loss,
    plot_training_loss_curves,
)
from visualization.prediction_plots import (
    plot_boundary_and_collocation_points,
    plot_model_comparison,
    plot_sensor_locations,
)


class RoleAPhysicsInterface:
    """Modular integration facade for AeroTwin collaborative roles.

    Allows external solver, geometry/collocation, and dashboard roles to supply
    validated sensor/collocation CSVs and consume structured temperature predictions,
    PDE residuals, and inverse thermal diffusivity estimates.
    """

    def __init__(self, config: Optional[AeroTwinConfig] = None) -> None:
        self.config = config or get_default_config(str(Path(__file__).resolve().parent))
        self.paths = self.config.ensure_output_dirs()
        self.device = get_device()

    def ingest_external_data(
        self,
        sensors_csv: Path | str,
        collocation_csv: Optional[Path | str] = None,
    ) -> Dict[str, pd.DataFrame]:
        sensor_df = load_sensor_csv(sensors_csv, self.config.domain)
        col_df = (
            load_collocation_csv(collocation_csv, self.config.domain)
            if collocation_csv is not None
            else None
        )
        return {"sensors_df": sensor_df, "collocation_df": col_df}

    def export_predictions_and_metrics(
        self,
        predictions_df: pd.DataFrame,
        metrics: Dict[str, Any],
        prefix: str = "role_a_export",
    ) -> Dict[str, Path]:
        pred_path = self.paths["outputs_predictions"] / f"{prefix}_predictions.csv"
        met_path = self.paths["outputs_metrics"] / f"{prefix}_metrics.json"
        predictions_df.to_csv(pred_path, index=False)
        with met_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        return {"predictions_csv": pred_path, "metrics_json": met_path}


def _load_or_prepare_data(config: AeroTwinConfig) -> Dict[str, Any]:
    root = Path(config.project_root)
    ref_path = root / "data" / "raw" / "fd_reference_solution.npz"
    sensors_path = root / "data" / "sensors.csv"
    col_path = root / "data" / "collocation_points.csv"
    train_path = root / "data" / "processed" / "sensors_train.csv"
    val_path = root / "data" / "processed" / "sensors_val.csv"

    if (
        ref_path.exists()
        and sensors_path.exists()
        and col_path.exists()
        and train_path.exists()
        and val_path.exists()
        and config.data.external_sensors_csv is None
        and config.data.external_collocation_csv is None
    ):
        return {
            "reference": load_reference_solution(ref_path),
            "sensors_df": load_sensor_csv(sensors_path, config.domain),
            "collocation_df": load_collocation_csv(col_path, config.domain),
            "train_df": load_sensor_csv(train_path, config.domain),
            "val_df": load_sensor_csv(val_path, config.domain),
        }

    return prepare_and_save_datasets(config)


def generate_all_visualizations(
    config: AeroTwinConfig,
    datasets: Dict[str, Any],
) -> None:
    """Generate all 10 required scientific plots from saved outputs."""
    paths = config.ensure_output_dirs()
    fig_dir = paths["outputs_figures"]
    pred_dir = paths["outputs_predictions"]
    met_dir = paths["outputs_metrics"]

    sensor_df = datasets["sensors_df"]
    col_df = datasets["collocation_df"]

    plot_sensor_locations(sensor_df, config.domain, fig_dir / "09_sensor_locations.png")
    plot_boundary_and_collocation_points(
        col_df, sensor_df, config.domain, fig_dir / "10_boundary_and_collocation_points.png"
    )

    pinn_pred_path = pred_dir / "pinn_predictions.csv"
    pinn_res_path = pred_dir / "pinn_residuals.csv"
    if pinn_pred_path.exists():
        pinn_pred_df = pd.read_csv(pinn_pred_path)
        plot_temperature_timesteps(
            pinn_pred_df, fig_dir / "01_temperature_timesteps.png", model_name="Custom PINN"
        )
        plot_actual_vs_predicted(
            pinn_pred_df, fig_dir / "02_actual_vs_predicted.png", model_name="Custom PINN"
        )
        plot_prediction_error_heatmap(
            pinn_pred_df, fig_dir / "03_pinn_prediction_error_heatmap.png", model_name="Custom PINN"
        )

    if pinn_res_path.exists():
        pinn_res_df = pd.read_csv(pinn_res_path)
        plot_pde_residual_heatmap(
            pinn_res_df, fig_dir / "04_pde_residual_heatmap.png", model_name="Custom PINN"
        )

    histories: Dict[str, pd.DataFrame] = {}
    for label, fname in [
        ("Standard MLP", "mlp_history.csv"),
        ("Custom PINN", "pinn_history.csv"),
        ("DeepXDE PINN", "deepxde_history.csv"),
    ]:
        fpath = met_dir / fname
        if fpath.exists():
            histories[label] = pd.read_csv(fpath)

    if histories:
        plot_training_loss_curves(histories, fig_dir / "05_training_loss_curves.png")

    if "Custom PINN" in histories:
        plot_data_vs_physics_loss(histories["Custom PINN"], fig_dir / "06_data_vs_physics_loss.png")

    inv_hist_path = met_dir / "inverse_pinn_history.csv"
    inv_sum_path = met_dir / "alpha_estimation_summary.csv"
    if inv_hist_path.exists():
        inv_hist_df = pd.read_csv(inv_hist_path)
        inv_sum_df = pd.read_csv(inv_sum_path) if inv_sum_path.exists() else None
        plot_alpha_convergence(inv_hist_df, fig_dir / "07_alpha_convergence.png", summary_df=inv_sum_df)

    comp_path = met_dir / "model_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        plot_model_comparison(comp_df, fig_dir / "08_model_comparison.png")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AeroTwin Role A - Physics-Informed Neural Networks for Turbine Blade Thermal Prediction"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=[
            "data",
            "mlp",
            "pinn",
            "deepxde",
            "inverse",
            "optimize",
            "evaluate",
            "visualize",
            "all",
        ],
        help="Execution stage to run.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility random seed.")
    parser.add_argument("--noise", type=float, default=0.015, help="Relative Gaussian sensor noise.")
    parser.add_argument("--alpha-true", type=float, default=0.05, help="Ground-truth thermal diffusivity.")
    parser.add_argument("--alpha-init", type=float, default=0.12, help="Initial alpha guess for inverse PINN.")
    parser.add_argument("--heat-source", type=float, default=0.0, help="Volumetric heat source Q.")
    parser.add_argument("--epochs-mlp", type=int, default=None, help="Override MLP epochs.")
    parser.add_argument("--epochs-pinn", type=int, default=None, help="Override custom PINN epochs.")
    parser.add_argument("--epochs-deepxde", type=int, default=None, help="Override DeepXDE epochs.")
    parser.add_argument("--epochs-inverse", type=int, default=None, help="Override inverse PINN epochs.")
    parser.add_argument("--lbfgs", action="store_true", help="Enable L-BFGS second-order refinement.")
    parser.add_argument("--inverse-sweep", action="store_true", help="Run multi-noise/multi-seed inverse sweep.")
    parser.add_argument("--sensors-csv", type=str, default=None, help="External sensor observations CSV.")
    parser.add_argument("--collocation-csv", type=str, default=None, help="External collocation points CSV.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    project_root = str(Path(__file__).resolve().parent)
    config = get_default_config(project_root=project_root)
    config.training.seed = args.seed
    config.data.noise_level = args.noise
    config.physics.alpha_true = args.alpha_true
    config.physics.alpha_init = args.alpha_init
    config.physics.heat_source_q = args.heat_source
    config.training.use_lbfgs_refinement = args.lbfgs
    config.data.external_sensors_csv = args.sensors_csv
    config.data.external_collocation_csv = args.collocation_csv

    if args.epochs_mlp is not None:
        config.training.epochs_mlp = args.epochs_mlp
    if args.epochs_pinn is not None:
        config.training.epochs_pinn = args.epochs_pinn
    if args.epochs_deepxde is not None:
        config.training.epochs_deepxde = args.epochs_deepxde
    if args.epochs_inverse is not None:
        config.training.epochs_inverse = args.epochs_inverse

    set_seed(config.training.seed)
    paths = config.ensure_output_dirs()
    config.save_json(paths["outputs_metrics"] / "model_config.json")

    print(f"AeroTwin Role A Physics Core | Compute Device: {describe_device()}")

    if args.mode == "data":
        prepare_and_save_datasets(config)
        print("Synthetic finite-difference datasets generated under data/.")
        return

    datasets = prepare_and_save_datasets(config) if args.mode == "all" else _load_or_prepare_data(config)

    mlp_res = None
    pinn_res = None
    dde_res = None
    inv_res = None

    if args.mode in ("mlp", "all"):
        mlp_res = train_baseline_mlp(
            config,
            datasets["train_df"],
            datasets["val_df"],
            ref_solution=datasets["reference"],
        )

    if args.mode in ("pinn", "all"):
        pinn_res = train_custom_pinn(
            config,
            datasets["train_df"],
            datasets["val_df"],
            datasets["collocation_df"],
            ref_solution=datasets["reference"],
        )
        if pinn_res.get("residuals_df") is not None:
            analyze_pde_residuals(
                pinn_res["residuals_df"],
                output_csv=paths["outputs_predictions"] / "pinn_residual_summary.csv",
            )

    if args.mode in ("deepxde", "all"):
        dde_res = train_deepxde_pinn(
            config,
            sensor_df=datasets["train_df"],
            ref_solution=datasets["reference"],
        )

    if args.mode in ("inverse", "all"):
        inv_res = train_inverse_pinn(
            config,
            sensor_df=datasets["sensors_df"],
            collocation_df=datasets["collocation_df"],
            ref_solution=datasets["reference"],
        )
        if args.inverse_sweep or args.mode == "all":
            run_inverse_noise_and_seed_experiments(
                config,
                ref_solution=datasets["reference"],
                epochs=min(config.training.epochs_inverse, 2000),
            )

    if args.mode == "optimize":
        run_hyperparameter_experiments(
            config,
            datasets["train_df"],
            datasets["val_df"],
            datasets["reference"],
        )

    if args.mode in ("evaluate", "all"):
        device = get_device()
        if mlp_res is None and (paths["outputs_models"] / "mlp_baseline.pth").exists():
            m, meta = load_pytorch_model(
                paths["outputs_models"] / "mlp_baseline.pth", ThermalMLP, device=device
            )
            mlp_res = {"model": m, "train_time_sec": meta.get("train_time_sec", 0.0)}

        if pinn_res is None and (paths["outputs_models"] / "pinn_best.pth").exists():
            m, meta = load_pytorch_model(
                paths["outputs_models"] / "pinn_best.pth", ThermalPINN, device=device
            )
            pinn_res = {"model": m, "train_time_sec": meta.get("train_time_sec", 0.0)}

        if inv_res is None and (paths["outputs_models"] / "inverse_pinn.pth").exists():
            m, meta = load_pytorch_model(
                paths["outputs_models"] / "inverse_pinn.pth",
                InverseThermalPINN,
                device=device,
                alpha_init=config.physics.alpha_init,
            )
            inv_res = {"model": m, "summary": meta}

        comp = compare_all_models(
            config=config,
            ref_solution=datasets["reference"],
            mlp_result=mlp_res,
            pinn_result=pinn_res,
            deepxde_result=dde_res,
            inverse_result=inv_res,
        )
        print("\n=== Role A Model Evaluation Summary ===")
        print(comp["comparison_df"].to_string(index=False))

    if args.mode in ("visualize", "all"):
        generate_all_visualizations(config, datasets)
        print(f"Visualizations saved to {paths['outputs_figures']}.")


if __name__ == "__main__":
    main()
