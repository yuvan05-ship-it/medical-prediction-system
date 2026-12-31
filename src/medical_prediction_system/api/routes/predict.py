"""
Prediction API Route.

POST /predict/{module} - Prediction with enhancement and Grad-CAM.
"""

import time
import base64
import io
import os
from fastapi import APIRouter, HTTPException, Depends, status, Path, UploadFile, File, Form
from typing import Dict, List, Optional, Any

from medical_prediction_system.api.schemas.requests import ModuleName, BatchPredictRequest
from medical_prediction_system.api.schemas.responses import (
    PredictResponse,
    PathologyPrediction,
    GradCAMResponse,
    ErrorResponse,
)
from medical_prediction_system.api.dependencies import (
    load_chest_xray_model,
    get_gradcam,
    get_model_path,
    preprocess_image_base64,
    image_to_base64,
    create_heatmap_overlay,
)
from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, PipelineConfig
from medical_prediction_system.explainability.gradcam import GradCAM
from medical_prediction_system.explainability.visualization import (
    overlay_heatmap,
    heatmap_to_base64,
    overlay_to_base64,
)
from medical_prediction_system.modules.chest_xray import CHEST_XRAY_PATHOLOGIES

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

router = APIRouter(prefix="/predict", tags=["prediction"])


# Module-specific configurations
MODULE_CONFIGS = {
    ModuleName.CHEST_XRAY: {
        "pathologies": CHEST_XRAY_PATHOLOGIES,
        "input_size": (224, 224),
        "task_type": "multi_label",
        "threshold": 0.5,
    },
    ModuleName.RETINOPATHY: {
        "pathologies": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
        "input_size": (224, 224),
        "task_type": "multi_class",
        "threshold": 0.5,
    },
    ModuleName.KIDNEY: {
        "pathologies": ["Normal", "Stone", "Cyst", "Tumor", "Hydronephrosis"],
        "input_size": (224, 224),
        "task_type": "multi_class",
        "threshold": 0.5,
    },
    ModuleName.ECG: {
        "pathologies": ["Normal", "AFib", "Bradycardia", "Tachycardia", "Other Arrhythmia"],
        "input_size": (224, 224),  # ECG as spectrogram
        "task_type": "multi_class",
        "threshold": 0.5,
    },
}


def get_module_model(module: ModuleName, model_path: Optional[str] = None) -> torch.nn.Module:
    """Get model for module."""
    if module == ModuleName.CHEST_XRAY:
        return load_chest_xray_model(model_path)
    else:
        # For other modules, create a placeholder model
        # In production, implement proper model loading
        from medical_prediction_system.modules.chest_xray.model import create_chest_xray_classifier
        model = create_chest_xray_classifier(num_classes=len(MODULE_CONFIGS[module]["pathologies"]))
        model.eval()
        return model


def run_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    module: ModuleName,
    threshold: float,
    tta: bool = False,
) -> Dict[str, Any]:
    """Run model inference."""
    model.eval()
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    config = MODULE_CONFIGS[module]
    num_classes = len(config["pathologies"])

    with torch.no_grad():
        if tta:
            # Test-time augmentation: original + horizontal flip
            output1 = model(input_tensor)
            flipped = torch.flip(input_tensor, dims=[3])
            output2 = model(flipped)
            output = (output1 + output2) / 2
        else:
            output = model(input_tensor)

    # Handle output shape
    if output.dim() == 1:
        output = output.unsqueeze(0)

    # Apply sigmoid/softmax based on task type
    if config["task_type"] == "multi_label":
        probs = torch.sigmoid(output).squeeze(0).cpu().numpy()
        preds = (probs >= threshold).astype(int)
    else:
        probs = F.softmax(output, dim=1).squeeze(0).cpu().numpy()
        preds = np.zeros_like(probs)
        preds[np.argmax(probs)] = 1

    return {
        "probabilities": probs,
        "predictions": preds,
        "raw_output": output.squeeze(0).cpu().numpy(),
    }


def create_pathology_predictions(
    probs: np.ndarray,
    preds: np.ndarray,
    pathologies: List[str],
    threshold: float,
) -> List[PathologyPrediction]:
    """Create pathology prediction objects."""
    predictions = []
    for i, (name, prob, pred) in enumerate(zip(pathologies, probs, preds)):
        predictions.append(PathologyPrediction(
            name=name,
            probability=float(prob),
            prediction=int(pred),
            label=name,
        ))

    # Sort by probability descending
    predictions.sort(key=lambda x: x.probability, reverse=True)
    return predictions


@router.post(
    "/{module}",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        404: {"model": ErrorResponse, "description": "Module not found"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Predict with enhancement and Grad-CAM",
    description="Enhance image, run prediction, and generate Grad-CAM heatmap in one call.",
)
async def predict(
    file: UploadFile = File(..., description="Medical image file"),
    module: ModuleName = Path(..., description="Module to use for prediction"),
    denoising_method: str = Form("nlm", description="Denoising method"),
    nlm_h: float = Form(10.0, description="NLM filter strength"),
    clahe_clip_limit: float = Form(2.0, description="CLAHE clip limit"),
    unsharp_amount: float = Form(1.5, description="Unsharp masking amount"),
    threshold: float = Form(0.5, description="Classification threshold"),
    return_gradcam: bool = Form(True, description="Return Grad-CAM heatmap"),
    target_class: Optional[str] = Form(None, description="Target class for Grad-CAM"),
    tta: bool = Form(False, description="Use test-time augmentation"),
) -> PredictResponse:
    """
    Predict pathology from medical image with enhancement and explainability.

    Pipeline:
    1. Enhance image (denoise -> CLAHE -> unsharp)
    2. Run model inference
    3. Generate Grad-CAM heatmap for top prediction

    Args:
        file: Uploaded medical image file
        module: Module name (chest_xray, retinopathy, kidney, ecg)

    Returns:
        Original image, enhanced image, predictions, and Grad-CAM heatmap
    """
    total_start = time.time()

    try:
        # Validate module
        if module not in MODULE_CONFIGS:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Module '{module}' not implemented yet",
            )

        config = MODULE_CONFIGS[module]
        pathologies = config["pathologies"]
        input_size = config["input_size"]
        task_type = config["task_type"]

        # Load model
        model_path = get_model_path(module.value)
        if model_path is None and os.getenv("ALLOW_UNTRAINED_MODELS", "0") != "1":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No trained model available for module '{module.value}'. "
                       "Upload a checkpoint or set ALLOW_UNTRAINED_MODELS=1 to allow untrained models.",
            )
        model = get_module_model(module, model_path)

        # Step 1: Enhancement - Read uploaded file
        enhance_start = time.time()

        image_data = await file.read()
        original_pil = Image.open(io.BytesIO(image_data))

        if original_pil.mode != "RGB":
            original_pil = original_pil.convert("RGB")

        original_array = np.array(original_pil)

        # Convert to grayscale if medical image
        if original_array.ndim == 3:
            if np.allclose(original_array[:, :, 0], original_array[:, :, 1]) and \
               np.allclose(original_array[:, :, 1], original_array[:, :, 2]):
                original_array = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)

        # Store original as base64
        original_base64 = image_to_base64(original_array)

        # Create enhancement pipeline
        enhance_config = PipelineConfig(
            denoising_enabled=denoising_method.lower() != "none",
            denoising_method=denoising_method.lower(),
            nlm_h=nlm_h,
            contrast_enabled=True,
            clahe_clip_limit=clahe_clip_limit,
            sharpening_enabled=True,
            unsharp_amount=unsharp_amount,
        )

        pipeline = EnhancementPipeline(enhance_config)
        enhanced_array = pipeline.enhance(original_array)
        enhancement_time = (time.time() - enhance_start) * 1000

        # Step 2: Preprocess for model
        inference_start = time.time()

        # Convert enhanced to tensor
        enhanced_pil = Image.fromarray(enhanced_array if enhanced_array.dtype == np.uint8 else (enhanced_array * 255).astype(np.uint8))
        enhanced_pil = enhanced_pil.resize((input_size[1], input_size[0]), Image.Resampling.LANCZOS)
        enhanced_tensor = preprocess_image_base64(image_to_base64(np.array(enhanced_pil)), input_size)

        # Run inference
        inference_result = run_inference(
            model, enhanced_tensor, module, threshold, tta
        )
        inference_time = (time.time() - inference_start) * 1000

        # Create predictions
        predictions = create_pathology_predictions(
            inference_result["probabilities"],
            inference_result["predictions"],
            pathologies,
            threshold,
        )

        # Top prediction
        top_prediction = predictions[0] if predictions else None

        # Step 3: Grad-CAM
        gradcam_response = None
        gradcam_time = None

        if return_gradcam:
            gradcam_start = time.time()

            # Determine target class
            target_class_idx = None
            target_class_name = top_prediction.name if top_prediction else pathologies[0]

            if target_class:
                try:
                    target_class_idx = pathologies.index(target_class)
                    target_class_name = target_class
                except ValueError:
                    target_class_idx = np.argmax(inference_result["probabilities"])
                    target_class_name = pathologies[target_class_idx]
            else:
                target_class_idx = np.argmax(inference_result["probabilities"])
                target_class_name = pathologies[target_class_idx]

            # Generate Grad-CAM
            gradcam = get_gradcam(model, module.value)
            heatmap = gradcam.generate(enhanced_tensor, target_class_idx)

            # Create visualizations
            if enhanced_array.ndim == 2:
                enhanced_rgb = cv2.cvtColor(enhanced_array, cv2.COLOR_GRAY2RGB)
            else:
                enhanced_rgb = enhanced_array

            heatmap_resized = cv2.resize(heatmap, (enhanced_rgb.shape[1], enhanced_rgb.shape[0]))

            # Create overlay
            overlay = overlay_heatmap(enhanced_rgb, heatmap_resized, alpha=0.5)

            # Convert to base64
            heatmap_base64 = overlay_to_base64(enhanced_rgb, heatmap_resized, alpha=0.5)
            heatmap_raw_base64 = heatmap_to_base64(heatmap_resized)

            gradcam_time = (time.time() - gradcam_start) * 1000

            gradcam_response = GradCAMResponse(
                heatmap_base64=heatmap_base64,
                heatmap_raw_base64=heatmap_raw_base64,
                target_class=target_class_name,
            )

        # Enhanced image base64
        enhanced_base64 = image_to_base64(enhanced_array)

        total_time = (time.time() - total_start) * 1000

        return PredictResponse(
            module=module,
            original_image_base64=original_base64,
            enhanced_image_base64=enhanced_base64,
            predictions=predictions,
            top_prediction=top_prediction,
            gradcam=gradcam_response,
            processing_time_ms=total_time,
            enhancement_time_ms=enhancement_time,
            inference_time_ms=inference_time,
            gradcam_time_ms=gradcam_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )


@router.post(
    "/{module}/batch",
    response_model=List[PredictResponse],
    summary="Batch prediction",
    description="Predict multiple images at once (without Grad-CAM for speed).",
)
async def batch_predict(
    request: BatchPredictRequest,
    module: ModuleName = Path(..., description="Module to use"),
) -> List[PredictResponse]:
    """Batch prediction for multiple images."""
    if module not in MODULE_CONFIGS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Module '{module}' not implemented",
        )

    results = []
    for img_base64 in request.images_base64:
        image_bytes = base64.b64decode(img_base64)
        upload_file = UploadFile(filename="image.png", file=io.BytesIO(image_bytes))
        result = await predict(
            file=upload_file,
            module=module,
            denoising_method="nlm",
            nlm_h=10.0,
            clahe_clip_limit=2.0,
            unsharp_amount=1.5,
            threshold=request.threshold,
            return_gradcam=request.return_gradcam,
            tta=False,
        )
        results.append(result)

    return results


@router.get(
    "/modules",
    summary="List available modules",
    description="Get list of available prediction modules and their configurations.",
)
async def list_modules() -> Dict:
    """List available prediction modules."""
    modules = {}
    for name, config in MODULE_CONFIGS.items():
        modules[name.value] = {
            "pathologies": config["pathologies"],
            "input_size": config["input_size"],
            "task_type": config["task_type"],
            "num_classes": len(config["pathologies"]),
        }
    return {"modules": modules}


@router.get(
    "/{module}/info",
    summary="Get module info",
    description="Get detailed information about a specific module.",
)
async def get_module_info(module: ModuleName = Path(...)) -> Dict:
    """Get module information."""
    if module not in MODULE_CONFIGS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Module '{module}' not found",
        )

    config = MODULE_CONFIGS[module]
    model_path = get_model_path(module.value)

    return {
        "module": module.value,
        "backbone": "densenet121" if module == ModuleName.CHEST_XRAY else "resnet50",
        "num_classes": len(config["pathologies"]),
        "class_names": config["pathologies"],
        "task_type": config["task_type"],
        "input_size": list(config["input_size"]),
        "model_loaded": model_path is not None,
        "model_path": model_path,
    }