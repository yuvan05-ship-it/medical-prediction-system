"""
Streamlit Frontend for Medical Prediction System.

Run with: streamlit run src/frontend/app.py
"""

import streamlit as st
import requests
import base64
import io
import time
from PIL import Image
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Medical Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #1565c0;
    }
    .prediction-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .positive-prediction {
        border-left-color: #dc3545;
    }
    .negative-prediction {
        border-left-color: #28a745;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_BASE_URL = st.secrets.get("API_BASE_URL", "http://localhost:8000")


# Session state initialization
if "history" not in st.session_state:
    st.session_state.history = []


def call_api(endpoint: str, data: dict, method: str = "POST") -> dict:
    """Call API endpoint with JSON body."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "POST":
            response = requests.post(url, json=data, timeout=60)
        else:
            response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Please ensure the backend is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out. The model may be loading.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ API Error: {e.response.status_code} - {e.response.text}")
        return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def call_api_form(endpoint: str, data: dict, files: dict = None) -> dict:
    """Call API endpoint with multipart/form-data (file upload)."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        response = requests.post(url, data=data, files=files, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Please ensure the backend is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("❌ Request timed out. The model may be loading.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ API Error: {e.response.status_code} - {e.response.text}")
        return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def base64_to_image(base64_str: str) -> Image.Image:
    """Convert base64 string to PIL Image."""
    img_data = base64.b64decode(base64_str)
    return Image.open(io.BytesIO(img_data))


def display_images_side_by_side(original_b64: str, enhanced_b64: str, gradcam_b64: str = None):
    """Display original, enhanced, and Grad-CAM images side by side."""
    cols = st.columns(3 if gradcam_b64 else 2)

    with cols[0]:
        st.markdown("**Original Image**")
        st.image(base64_to_image(original_b64), use_container_width=True)

    with cols[1]:
        st.markdown("**Enhanced Image**")
        st.image(base64_to_image(enhanced_b64), use_container_width=True)

    if gradcam_b64:
        with cols[2]:
            st.markdown("**Grad-CAM Heatmap**")
            st.image(base64_to_image(gradcam_b64), use_container_width=True)


def display_predictions(predictions: list, top_prediction: dict = None):
    """Display prediction results."""
    if top_prediction:
        st.markdown("### 🎯 Top Prediction")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Pathology", top_prediction.get("label", top_prediction["name"]))
        with col2:
            st.metric("Confidence", f"{top_prediction['probability']:.1%}")
        with col3:
            status = "✅ Positive" if top_prediction["prediction"] == 1 else "❌ Negative"
            st.metric("Prediction", status)

    st.markdown("### 📊 All Predictions")

    # Create DataFrame for visualization
    df = pd.DataFrame(predictions)
    df["Status"] = df["prediction"].apply(lambda x: "Positive" if x == 1 else "Negative")
    df["Confidence"] = df["probability"].apply(lambda x: f"{x:.1%}")

    # Bar chart
    fig = px.bar(
        df.sort_values("probability", ascending=True),
        x="probability",
        y="name",
        orientation="h",
        color="prediction",
        color_discrete_map={1: "#dc3545", 0: "#28a745"},
        labels={"probability": "Probability", "name": "Pathology"},
        title="Prediction Probabilities",
    )
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Table
    st.dataframe(
        df[["name", "Confidence", "Status"]].rename(columns={"name": "Pathology"}),
        use_container_width=True,
        hide_index=True,
    )


def enhancement_page():
    """Image enhancement page."""
    st.markdown('<h1 class="main-header">🔧 Image Enhancement</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Apply denoising, contrast enhancement, and sharpening to medical images</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a medical image",
            type=["png", "jpg", "jpeg", "tif", "tiff", "dcm"],
            help="Supported formats: PNG, JPG, TIFF, DICOM",
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)

            # Convert to bytes for form upload to API
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            img_base64 = base64.b64encode(img_bytes).decode()

            # Enhancement parameters
            st.markdown("### Enhancement Parameters")

            denoising_method = st.selectbox(
                "Denoising Method",
                ["nlm", "dncnn", "unet", "none"],
                format_func=lambda x: {
                    "nlm": "Non-Local Means (NLM)",
                    "dncnn": "DnCNN (Deep Learning)",
                    "unet": "U-Net (Deep Learning)",
                    "none": "No Denoising",
                }[x],
            )

            if denoising_method == "nlm":
                nlm_h = st.slider("NLM Filter Strength (h)", 1.0, 30.0, 10.0, 0.5)
            else:
                nlm_h = 10.0

            clahe_clip = st.slider("CLAHE Clip Limit", 0.5, 8.0, 2.0, 0.1)
            unsharp_amount = st.slider("Unsharp Amount", 0.5, 3.0, 1.5, 0.1)

            return_intermediate = st.checkbox("Show Intermediate Stages", value=False)

            if st.button("🚀 Enhance Image", type="primary"):
                with st.spinner("Enhancing image..."):
                    start = time.time()
                    files = {"file": ("image.png", img_bytes, "image/png")}
                    form_data = {
                        "denoising_method": denoising_method,
                        "nlm_h": str(nlm_h),
                        "clahe_clip_limit": str(clahe_clip),
                        "unsharp_amount": str(unsharp_amount),
                        "return_intermediate": "true" if return_intermediate else "false",
                    }
                    result = call_api_form("/enhance", data=form_data, files=files)
                    elapsed = time.time() - start

                if result:
                    st.success(f"✅ Enhanced in {elapsed:.1f}s ({result['processing_time_ms']:.0f}ms)")

                    # Store in session for prediction page
                    st.session_state["last_enhanced"] = {
                        "original": result["original_image_base64"],
                        "enhanced": result["enhanced_image_base64"],
                        "intermediate": result.get("intermediate_stages"),
                    }

                    # Display results
                    st.markdown("### Results")
                    display_images_side_by_side(
                        result["original_image_base64"],
                        result["enhanced_image_base64"],
                    )

                    if return_intermediate and result.get("intermediate_stages"):
                        st.markdown("### Intermediate Stages")
                        stages = result["intermediate_stages"]
                        stage_cols = st.columns(len(stages))
                        for i, (stage_name, stage_b64) in enumerate(stages.items()):
                            with stage_cols[i]:
                                st.markdown(f"**{stage_name.replace('_', ' ').title()}**")
                                st.image(base64_to_image(stage_b64), use_container_width=True)

    with col2:
        if "last_enhanced" in st.session_state:
            st.markdown("### Last Enhanced Result")
            last = st.session_state["last_enhanced"]
            display_images_side_by_side(last["original"], last["enhanced"])

            if st.button("📤 Send to Prediction", type="secondary"):
                st.session_state["page"] = "prediction"
                st.rerun()


def prediction_page():
    """Prediction page with enhancement + Grad-CAM."""
    st.markdown('<h1 class="main-header">🔬 Disease Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enhance image, predict pathology, and visualize model attention with Grad-CAM</p>', unsafe_allow_html=True)

    # Module selection
    modules_response = call_api("/predict/modules", {}, method="GET")
    if not modules_response:
        return

    modules = modules_response.get("modules", {})
    module_names = list(modules.keys())

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Select Module")
        module = st.selectbox(
            "Prediction Module",
            module_names,
            format_func=lambda x: {
                "chest_xray": "🫁 Chest X-ray (14 pathologies)",
                "retinopathy": "👁️ Retinopathy (5 levels) - *Soon*",
                "kidney": "🫘 Kidney (5 conditions) - *Soon*",
                "ecg": "💓 ECG (5 arrhythmias) - *Soon*",
            }.get(x, x),
        )

        module_info = modules.get(module, {})
        st.info(f"**Task:** {module_info.get('task_type', 'N/A').replace('_', ' ').title()}\n\n"
                f"**Classes:** {module_info.get('num_classes', 'N/A')}\n\n"
                f"**Input Size:** {module_info.get('input_size', 'N/A')}")

        st.markdown("### Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a medical image",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key="pred_upload",
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)

            # Convert to bytes for form upload to API
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_bytes = buffered.getvalue()
            img_base64 = base64.b64encode(img_bytes).decode()

            # Parameters
            st.markdown("### Parameters")

            threshold = st.slider("Classification Threshold", 0.1, 0.9, 0.5, 0.05)
            return_gradcam = st.checkbox("Generate Grad-CAM", value=True)
            tta = st.checkbox("Test-Time Augmentation", value=False)

            denoising_method = st.selectbox("Denoising", ["nlm", "dncnn", "unet", "none"], key="pred_denoise")
            nlm_h = st.slider("NLM h", 1.0, 30.0, 10.0, 0.5) if denoising_method == "nlm" else 10.0
            clahe_clip = st.slider("CLAHE Clip", 0.5, 8.0, 2.0, 0.1, key="pred_clahe")
            unsharp_amount = st.slider("Unsharp Amount", 0.5, 3.0, 1.5, 0.1, key="pred_unsharp")

            if st.button("🔮 Predict", type="primary"):
                with st.spinner("Running prediction pipeline..."):
                    start = time.time()
                    files = {"file": ("image.png", img_bytes, "image/png")}
                    form_data = {
                        "module": module,
                        "threshold": str(threshold),
                        "return_gradcam": "true" if return_gradcam else "false",
                        "tta": "true" if tta else "false",
                        "denoising_method": denoising_method,
                        "nlm_h": str(nlm_h),
                        "clahe_clip_limit": str(clahe_clip),
                        "unsharp_amount": str(unsharp_amount),
                    }
                    result = call_api_form(f"/predict/{module}", data=form_data, files=files)
                    elapsed = time.time() - start

                if result:
                    st.success(f"✅ Completed in {elapsed:.1f}s")

                    # Store in history
                    st.session_state.history.insert(0, {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "module": module,
                        "image": img_base64,
                        "result": result,
                    })
                    st.session_state.history = st.session_state.history[:10]  # Keep last 10

                    # Display results
                    st.markdown("---")
                    display_results(result)

    with col2:
        # History
        if st.session_state.history:
            st.markdown("### 📜 Recent Predictions")
            for i, item in enumerate(st.session_state.history):
                with st.expander(f"{item['timestamp']} - {item['module']} - {item['result']['top_prediction']['label'] if item['result'].get('top_prediction') else 'N/A'}"):
                    res = item["result"]
                    display_images_side_by_side(
                        res["original_image_base64"],
                        res["enhanced_image_base64"],
                        res.get("gradcam", {}).get("heatmap_base64"),
                    )
                    if res.get("top_prediction"):
                        st.metric("Top Prediction", f"{res['top_prediction']['label']} ({res['top_prediction']['probability']:.1%})")


def display_results(result: dict):
    """Display prediction results."""
    # Images
    display_images_side_by_side(
        result["original_image_base64"],
        result["enhanced_image_base64"],
        result.get("gradcam", {}).get("heatmap_base64"),
    )

    # Timing metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Time", f"{result['processing_time_ms']:.0f}ms")
    with col2:
        st.metric("Enhancement", f"{result['enhancement_time_ms']:.0f}ms")
    with col3:
        st.metric("Inference", f"{result['inference_time_ms']:.0f}ms")
    with col4:
        if result.get("gradcam_time_ms"):
            st.metric("Grad-CAM", f"{result['gradcam_time_ms']:.0f}ms")

    # Predictions
    display_predictions(result["predictions"], result.get("top_prediction"))


def comparison_page():
    """Comparison page: Raw vs Enhanced training results."""
    st.markdown('<h1 class="main-header">📈 Model Comparison</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare model performance on raw vs enhanced images</p>', unsafe_allow_html=True)

    st.info("📊 This page shows comparison results from training. Run the benchmark scripts to generate data.")

    # Placeholder for comparison table
    comparison_data = {
        "Module": ["Chest X-ray", "Chest X-ray", "Retinopathy", "Retinopathy", "Kidney", "Kidney", "ECG", "ECG"],
        "Image Type": ["Raw", "Enhanced"] * 4,
        "Accuracy": [0.82, 0.87, 0.78, 0.84, 0.80, 0.85, 0.75, 0.82],
        "F1 (Macro)": [0.79, 0.85, 0.75, 0.82, 0.77, 0.83, 0.72, 0.80],
        "AUC (Macro)": [0.88, 0.92, 0.85, 0.90, 0.86, 0.91, 0.82, 0.88],
    }

    df = pd.DataFrame(comparison_data)

    st.markdown("### Performance Comparison (Example Data)")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Bar chart
    fig = px.bar(
        df,
        x="Module",
        y=["Accuracy", "F1 (Macro)", "AUC (Macro)"],
        color="Image Type",
        barmode="group",
        title="Raw vs Enhanced Performance",
        color_discrete_map={"Raw": "#ff7f0e", "Enhanced": "#1f77b4"},
    )
    st.plotly_chart(fig, use_container_width=True)


def settings_page():
    """Settings and info page."""
    st.markdown('<h1 class="main-header">⚙️ Settings & Info</h1>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### API Configuration")
        api_url = st.text_input("API Base URL", value=API_BASE_URL)
        if st.button("Test Connection"):
            result = call_api("/health", {}, method="GET")
            if result:
                st.success(f"✅ Connected! Status: {result['status']}")
                st.json(result)
            else:
                st.error("❌ Connection failed")

    with col2:
        st.markdown("### System Info")
        st.markdown("""
        **Medical Prediction System v0.1.0**

        **Modules:**
        - Chest X-ray: DenseNet121, 14 pathologies
        - Retinopathy: ResNet50, 5 levels (coming soon)
        - Kidney: EfficientNet-B0, 5 conditions (coming soon)
        - ECG: ConvNeXt-Tiny, 5 arrhythmias (coming soon)

        **Enhancement Pipeline:**
        1. Denoising: NLM / DnCNN / U-Net
        2. Contrast: CLAHE
        3. Sharpening: Unsharp Masking

        **Explainability:** Grad-CAM / Grad-CAM++
        """)

    st.markdown("### Medical Disclaimer")
    st.warning("""
    ⚠️ **IMPORTANT MEDICAL DISCLAIMER**

    This system is for **research and educational purposes only**. It is **NOT** a medical device
    and has **NOT** been approved by any regulatory body (FDA, CE, etc.) for clinical use.

    - Do NOT use for medical diagnosis or treatment decisions
    - Always consult qualified healthcare professionals
    - Model predictions may be incorrect
    - No liability for any medical decisions based on this system
    """)


def main():
    """Main Streamlit app."""
    # Sidebar navigation
    st.sidebar.markdown("# 🏥 Medical Prediction System")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["🔬 Prediction", "🔧 Enhancement", "📈 Comparison", "⚙️ Settings"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Stats")
    st.sidebar.metric("Predictions Made", len(st.session_state.history))
    st.sidebar.metric("API Status", "🟢 Connected" if API_BASE_URL else "🔴 Disconnected")

    st.sidebar.markdown("---")
    st.sidebar.caption("v0.1.0 | Research Use Only")

    # Route to page
    if page == "🔬 Prediction":
        prediction_page()
    elif page == "🔧 Enhancement":
        enhancement_page()
    elif page == "📈 Comparison":
        comparison_page()
    elif page == "⚙️ Settings":
        settings_page()


if __name__ == "__main__":
    main()