"""
Grad-CAM Visualization Utilities.

Functions for creating heatmap overlays, visualizations, and saving results.
"""

import numpy as np
import cv2
import base64
import io
from typing import Optional, Tuple, List, Dict, Any
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
    image_alpha: float = 1.0,
) -> np.ndarray:
    """
    Overlay heatmap on image.

    Args:
        image: Original image (H, W) or (H, W, 3), range [0, 255] or [0, 1]
        heatmap: Heatmap (H, W), range [0, 1] or [0, 255]
        alpha: Heatmap opacity (0-1)
        colormap: OpenCV colormap
        image_alpha: Original image opacity

    Returns:
        Overlay image (H, W, 3), range [0, 255], uint8
    """
    # Ensure image is uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    # Ensure heatmap is uint8
    if heatmap.dtype != np.uint8:
        if heatmap.max() <= 1.0:
            heatmap = (heatmap * 255).astype(np.uint8)
        else:
            heatmap = heatmap.astype(np.uint8)

    # Handle grayscale image
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    # Resize heatmap to match image
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Apply colormap to heatmap
    heatmap_colored = cv2.applyColorMap(heatmap, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(image, image_alpha, heatmap_colored, alpha, 0)

    return overlay


def create_gradcam_visualization(
    original_image: np.ndarray,
    enhanced_image: np.ndarray,
    heatmap: np.ndarray,
    predictions: List[Dict[str, Any]],
    target_class: str,
    figsize: Tuple[int, int] = (20, 5),
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create comprehensive Grad-CAM visualization panel.

    Args:
        original_image: Original input image (H, W, 3) or (H, W)
        enhanced_image: Enhanced image (H, W, 3) or (H, W)
        heatmap: Grad-CAM heatmap (H, W) in [0, 1]
        predictions: List of dicts with keys: name, probability, prediction, label
        target_class: Target class name for Grad-CAM
        figsize: Figure size
        alpha: Heatmap overlay alpha

    Returns:
        Visualization as numpy array (H, W, 3), uint8
    """
    # Ensure images are uint8
    for img in [original_image, enhanced_image]:
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)

    # Create overlays
    original_overlay = overlay_heatmap(original_image, heatmap, alpha=alpha)
    enhanced_overlay = overlay_heatmap(enhanced_image, heatmap, alpha=alpha)

    # Create heatmap colormap visualization
    heatmap_vis = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_vis = cv2.cvtColor(heatmap_vis, cv2.COLOR_BGR2RGB)

    # Resize all to same height
    h, w = original_image.shape[:2]
    target_h = h

    def resize_to_height(img, target_h):
        if img.shape[0] != target_h:
            scale = target_h / img.shape[0]
            new_w = int(img.shape[1] * scale)
            return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
        return img

    original_image = resize_to_height(original_image, target_h)
    enhanced_image = resize_to_height(enhanced_image, target_h)
    original_overlay = resize_to_height(original_overlay, target_h)
    enhanced_overlay = resize_to_height(enhanced_overlay, target_h)
    heatmap_vis = resize_to_height(heatmap_vis, target_h)

    # Create matplotlib figure
    fig, axes = plt.subplots(1, 5, figsize=figsize, dpi=100)
    fig.suptitle(f"Grad-CAM Visualization - Target: {target_class}", fontsize=14, fontweight='bold')

    # Original
    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    # Enhanced
    axes[1].imshow(enhanced_image)
    axes[1].set_title("Enhanced Image")
    axes[1].axis('off')

    # Original + Heatmap
    axes[2].imshow(original_overlay)
    axes[2].set_title(f"Original + Grad-CAM\n(α={alpha})")
    axes[2].axis('off')

    # Enhanced + Heatmap
    axes[3].imshow(enhanced_overlay)
    axes[3].set_title(f"Enhanced + Grad-CAM\n(α={alpha})")
    axes[3].axis('off')

    # Raw heatmap
    im = axes[4].imshow(heatmap_vis)
    axes[4].set_title("Raw Heatmap")
    axes[4].axis('off')
    plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    # Add prediction info as text
    pred_text = "\n".join([
        f"{p.get('label', p['name'])}: {p['probability']:.2%} {'✓' if p['prediction'] else '✗'}"
        for p in predictions[:5]
    ])
    fig.text(0.5, 0.02, pred_text, ha='center', fontsize=10, wrap=True)

    plt.tight_layout()

    # Convert to numpy array
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)

    return vis_array


def save_gradcam_result(
    output_path: str,
    original_image: np.ndarray,
    enhanced_image: np.ndarray,
    heatmap: np.ndarray,
    predictions: List[Dict[str, Any]],
    target_class: str,
    alpha: float = 0.5,
) -> None:
    """
    Save Grad-CAM visualization to file.

    Args:
        output_path: Output file path
        original_image: Original image
        enhanced_image: Enhanced image
        heatmap: Heatmap
        predictions: Predictions list
        target_class: Target class
        alpha: Overlay alpha
    """
    vis = create_gradcam_visualization(
        original_image, enhanced_image, heatmap,
        predictions, target_class, alpha=alpha
    )
    cv2.imwrite(output_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def heatmap_to_base64(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> str:
    """Convert heatmap to base64 encoded PNG."""
    if heatmap.max() <= 1.0:
        heatmap = (heatmap * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)

    heatmap_colored = cv2.applyColorMap(heatmap, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(heatmap_colored)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def overlay_to_base64(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> str:
    """Create overlay and convert to base64."""
    overlay = overlay_heatmap(image, heatmap, alpha=alpha, colormap=colormap)

    pil_img = Image.fromarray(overlay)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_to_base64(image: np.ndarray) -> str:
    """Convert numpy image to base64 encoded PNG."""
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    pil_img = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def create_comparison_grid(
    images: List[np.ndarray],
    titles: List[str],
    rows: int = 1,
    cols: int = None,
    figsize: Tuple[int, int] = (15, 5),
) -> np.ndarray:
    """
    Create comparison grid of images.

    Args:
        images: List of images
        titles: List of titles
        rows: Number of rows
        cols: Number of columns (auto if None)
        figsize: Figure size

    Returns:
        Grid visualization as numpy array
    """
    n = len(images)
    if cols is None:
        cols = n
    if rows * cols < n:
        rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=figsize, dpi=100)
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    axes = axes.flatten()

    for i, (img, title) in enumerate(zip(images, titles)):
        if i < len(axes):
            ax = axes[i]
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')

    # Hide unused axes
    for i in range(n, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    fig.canvas.draw()
    vis_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    vis_array = vis_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)

    return vis_array


def apply_colormap(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Apply OpenCV colormap to heatmap."""
    if heatmap.max() <= 1.0:
        heatmap = (heatmap * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)

    colored = cv2.applyColorMap(heatmap, colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Normalize heatmap to [0, 1]."""
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin < 1e-8:
        return np.zeros_like(heatmap)
    return (heatmap - hmin) / (hmax - hmin)


def threshold_heatmap(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Apply threshold to heatmap (values below become 0)."""
    normalized = normalize_heatmap(heatmap)
    return np.where(normalized >= threshold, normalized, 0)


def blend_heatmaps(heatmaps: List[np.ndarray], weights: List[float] = None) -> np.ndarray:
    """Blend multiple heatmaps."""
    if weights is None:
        weights = [1.0 / len(heatmaps)] * len(heatmaps)

    blended = np.zeros_like(heatmaps[0], dtype=np.float32)
    for hm, w in zip(heatmaps, weights):
        blended += normalize_heatmap(hm) * w

    return normalize_heatmap(blended)