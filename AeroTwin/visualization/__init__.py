"""Scientific plotting utilities for AeroTwin Role A."""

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

__all__ = [
    "plot_temperature_timesteps",
    "plot_actual_vs_predicted",
    "plot_prediction_error_heatmap",
    "plot_pde_residual_heatmap",
    "plot_training_loss_curves",
    "plot_data_vs_physics_loss",
    "plot_alpha_convergence",
    "plot_model_comparison",
    "plot_sensor_locations",
    "plot_boundary_and_collocation_points",
]
