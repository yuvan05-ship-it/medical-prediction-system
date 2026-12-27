"""
Enhancement API Route.

POST /enhance - Image enhancement endpoint.
"""

import time
import base64
import io
from fastapi import APIRouter, HTTPException, Depends, status, UploadFile, File, Form
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image

from medical_prediction_system.api.schemas.responses import EnhanceResponse, ErrorResponse
from medical_prediction_system.api.dependencies import (
    numpy_to_base64,
    image_to_base64,
)
from medical_prediction_system.enhancement.pipeline import EnhancementPipeline, PipelineConfig

router = APIRouter(prefix="/enhance", tags=["enhancement"])


@router.post(
    "",
    response_model=EnhanceResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Enhance medical image",
    description="Apply denoising, contrast enhancement, and sharpening to medical image.",
)
async def enhance_image(
    file: UploadFile = File(..., description="Medical image file"),
    denoising_method: str = Form("nlm", description="Denoising method"),
    nlm_h: float = Form(10.0, description="NLM filter strength"),
    clahe_clip_limit: float = Form(2.0, description="CLAHE clip limit"),
    unsharp_amount: float = Form(1.5, description="Unsharp masking amount"),
    return_intermediate: bool = Form(False, description="Return intermediate stages"),
) -> EnhanceResponse:
    """
    Enhance a medical image using the enhancement pipeline.

    Pipeline order:
    1. Denoising (NLM / DnCNN / U-Net)
    2. Contrast Enhancement (CLAHE)
    3. Sharpening (Unsharp Masking)

    Args:
        file: Uploaded medical image file

    Returns:
        Enhanced image and optional intermediate stages
    """
    start_time = time.time()

    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # Convert to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        original_array = np.array(image)

        # Convert to grayscale if needed (medical images often grayscale)
        if original_array.ndim == 3 and original_array.shape[2] == 3:
            if np.allclose(original_array[:, :, 0], original_array[:, :, 1]) and \
               np.allclose(original_array[:, :, 1], original_array[:, :, 2]):
                original_array = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)

        # Store original for response
        original_base64 = image_to_base64(original_array)

        # Create pipeline with request parameters
        config = PipelineConfig(
            denoising_enabled=denoising_method.lower() != "none",
            denoising_method=denoising_method.lower(),
            nlm_h=nlm_h,
            contrast_enabled=True,
            clahe_clip_limit=clahe_clip_limit,
            sharpening_enabled=True,
            unsharp_amount=unsharp_amount,
        )

        pipeline = EnhancementPipeline(config)

        # Process image
        enhance_start = time.time()
        result = pipeline.process(original_array)
        enhancement_time = (time.time() - enhance_start) * 1000

        # Get enhanced image
        enhanced_array = result.enhanced_image

        # Prepare response
        enhanced_base64 = image_to_base64(enhanced_array)

        intermediate_stages = None
        if return_intermediate:
            intermediate_stages = {}
            if result.denoised_image is not None:
                intermediate_stages["denoised"] = image_to_base64(result.denoised_image)
            if result.contrast_enhanced_image is not None:
                intermediate_stages["contrast_enhanced"] = image_to_base64(result.contrast_enhanced_image)
            if result.sharpened_image is not None:
                intermediate_stages["sharpened"] = image_to_base64(result.sharpened_image)

        total_time = (time.time() - start_time) * 1000

        return EnhanceResponse(
            enhanced_image_base64=enhanced_base64,
            original_image_base64=original_base64,
            intermediate_stages=intermediate_stages,
            processing_time_ms=total_time,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Enhancement failed: {str(e)}",
        )


@router.get(
    "/methods",
    summary="List available enhancement methods",
    description="Get list of available denoising methods and their parameters.",
)
async def list_enhancement_methods() -> Dict:
    """List available enhancement methods and default parameters."""
    return {
        "denoising_methods": [
            {
                "name": "nlm",
                "description": "Non-Local Means denoising",
                "parameters": ["nlm_h"],
                "default_params": {"nlm_h": 10.0},
            },
            {
                "name": "dncnn",
                "description": "DnCNN deep learning denoising",
                "parameters": [],
                "default_params": {},
            },
            {
                "name": "unet",
                "description": "U-Net deep learning denoising",
                "parameters": [],
                "default_params": {},
            },
            {
                "name": "none",
                "description": "No denoising",
                "parameters": [],
                "default_params": {},
            },
        ],
        "contrast_methods": [
            {
                "name": "clahe",
                "description": "Contrast Limited Adaptive Histogram Equalization",
                "parameters": ["clahe_clip_limit"],
                "default_params": {"clahe_clip_limit": 2.0},
            },
        ],
        "sharpening_methods": [
            {
                "name": "unsharp",
                "description": "Unsharp masking",
                "parameters": ["unsharp_amount"],
                "default_params": {"unsharp_amount": 1.5},
            },
        ],
    }