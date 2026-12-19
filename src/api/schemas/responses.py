"""
Response schemas for API endpoints.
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


class PathologyPrediction(BaseModel):
    """Single pathology prediction."""
    name: str
    probability: float
    prediction: int  # 0 or 1
    label: Optional[str] = None  # Human-readable label


class GradCAMResponse(BaseModel):
    """Grad-CAM heatmap response."""
    heatmap_base64: str = Field(..., description="Base64 encoded heatmap overlay")
    heatmap_raw_base64: Optional[str] = Field(None, description="Raw heatmap (grayscale)")
    target_class: str = Field(..., description="Class used for Grad-CAM")


class EnhanceResponse(BaseModel):
    """Response for image enhancement."""
    enhanced_image_base64: str = Field(..., description="Base64 encoded enhanced image")
    original_image_base64: str = Field(..., description="Base64 encoded original image")
    intermediate_stages: Optional[Dict[str, str]] = Field(None, description="Intermediate stage images (base64)")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class PredictResponse(BaseModel):
    """Response for prediction with enhancement."""
    module: ModuleName
    # Original image
    original_image_base64: str = Field(..., description="Base64 encoded original image")
    # Enhanced image
    enhanced_image_base64: str = Field(..., description="Base64 encoded enhanced image")
    # Predictions
    predictions: List[PathologyPrediction] = Field(..., description="List of pathology predictions")
    # Top prediction summary
    top_prediction: Optional[PathologyPrediction] = Field(None, description="Highest confidence prediction")
    # Grad-CAM
    gradcam: Optional[GradCAMResponse] = Field(None, description="Grad-CAM heatmap")
    # Metadata
    processing_time_ms: float = Field(..., description="Total processing time")
    enhancement_time_ms: float = Field(..., description="Enhancement time")
    inference_time_ms: float = Field(..., description="Model inference time")
    gradcam_time_ms: Optional[float] = Field(None, description="Grad-CAM generation time")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "0.1.0"
    models_loaded: Dict[str, bool] = {}


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    code: int = 500


class ModelInfoResponse(BaseModel):
    """Model information."""
    module: ModuleName
    backbone: str
    num_classes: int
    class_names: List[str]
    task_type: str
    input_size: List[int]