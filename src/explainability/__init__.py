"""
Explainability package - Grad-CAM and visualization.
"""

from medical_prediction_system.explainability.gradcam import (
    GradCAM,
    GradCAMpp,
    MultiLayerGradCAM,
    create_gradcam_for_model,
    get_gradcam_target_layer,
)
from medical_prediction_system.explainability.visualization import (
    overlay_heatmap,
    create_gradcam_visualization,
    save_gradcam_result,
    heatmap_to_base64,
    overlay_to_base64,
    image_to_base64,
    create_comparison_grid,
    apply_colormap,
    normalize_heatmap,
    threshold_heatmap,
    blend_heatmaps,
)

__all__ = [
    "GradCAM",
    "GradCAMpp",
    "MultiLayerGradCAM",
    "create_gradcam_for_model",
    "get_gradcam_target_layer",
    "overlay_heatmap",
    "create_gradcam_visualization",
    "save_gradcam_result",
    "heatmap_to_base64",
    "overlay_to_base64",
    "image_to_base64",
    "create_comparison_grid",
    "apply_colormap",
    "normalize_heatmap",
    "threshold_heatmap",
    "blend_heatmaps",
]