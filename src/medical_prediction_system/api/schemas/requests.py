"""
Request schemas for API endpoints.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class ModuleName(str, Enum):
    """Supported module names."""
    CHEST_XRAY = "chest_xray"
    RETINOPATHY = "retinopathy"
    KIDNEY = "kidney"
    ECG = "ecg"


class EnhanceRequest(BaseModel):
    """Request for image enhancement."""
    image_base64: str = Field(..., description="Base64 encoded image")
    denoising_method: Optional[str] = Field("nlm", description="Denoising method: nlm, dncnn, unet, none")
    nlm_h: Optional[float] = Field(10.0, description="NLM filter strength")
    clahe_clip_limit: Optional[float] = Field(2.0, description="CLAHE clip limit")
    unsharp_amount: Optional[float] = Field(1.5, description="Unsharp masking amount")
    return_intermediate: Optional[bool] = Field(False, description="Return intermediate stages")


class PredictRequest(BaseModel):
    """Request for prediction with enhancement."""
    image_base64: str = Field(..., description="Base64 encoded image")
    module: ModuleName = Field(..., description="Module to use for prediction")
    # Enhancement parameters
    denoising_method: Optional[str] = Field("nlm", description="Denoising method")
    nlm_h: Optional[float] = Field(10.0, description="NLM filter strength")
    clahe_clip_limit: Optional[float] = Field(2.0, description="CLAHE clip limit")
    unsharp_amount: Optional[float] = Field(1.5, description="Unsharp masking amount")
    # Prediction parameters
    threshold: Optional[float] = Field(0.5, description="Classification threshold")
    return_gradcam: Optional[bool] = Field(True, description="Return Grad-CAM heatmap")
    target_class: Optional[str] = Field(None, description="Target class for Grad-CAM (None = max)")
    tta: Optional[bool] = Field(False, description="Use test-time augmentation")


class BatchPredictRequest(BaseModel):
    """Request for batch prediction."""
    images_base64: List[str] = Field(..., description="List of base64 encoded images")
    module: ModuleName = Field(..., description="Module to use")
    threshold: Optional[float] = Field(0.5)
    return_gradcam: Optional[bool] = Field(False)