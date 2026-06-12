import os
import json
import logging
import numpy as np
import cv2
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from typing import List, Dict, Any, Tuple

# Set page configuration
st.set_page_config(
    page_title="Bangla Handwritten Word Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium glassmorphic UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background: radial-gradient(circle at 10% 20%, rgba(90, 18, 142, 0.1) 0%, rgba(10, 10, 20, 0.0) 90%);
    }
    
    .stApp {
        background-color: #0d0e15;
        color: #f1f1f1;
    }
    
    /* Title Styling */
    .app-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff8a00, #e52e71, #ab26eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .app-subtitle {
        font-size: 1.2rem;
        color: #8a8d9f;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphic card styling */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 24px;
        margin-bottom: 20px;
    }
    
    .result-card {
        background: linear-gradient(135deg, rgba(229, 46, 113, 0.1) 0%, rgba(171, 38, 235, 0.1) 100%);
        border: 1px solid rgba(229, 46, 113, 0.2);
    }
    
    .char-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: transform 0.2s;
    }
    
    .char-card:hover {
        transform: translateY(-5px);
        border-color: #e52e71;
    }
    
    /* Result fonts */
    .word-result {
        font-size: 4rem;
        font-weight: bold;
        color: #00ffcc;
        text-shadow: 0 0 10px rgba(0, 255, 204, 0.3);
        letter-spacing: 2px;
    }
    
    .char-badge {
        font-size: 2.2rem;
        color: #ffffff;
        font-weight: bold;
        margin-bottom: 5px;
    }
    
    .confidence-badge {
        font-size: 0.9rem;
        color: #ff8a00;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model and labels
@st.cache_resource
def load_ocr_model() -> Tuple[Any, Dict[str, Any], Dict[str, str], bool]:
    """Loads model, config, labels, and returns status."""
    model_path = "models/model.keras"
    config_path = "models/model_config.json"
    labels_path = "labels.json"
    
    # 1. Load labels.json (Always required)
    if not os.path.exists(labels_path):
        return None, {}, {}, False
        
    with open(labels_path, "r", encoding="utf-8") as f:
        labels_dict = json.load(f)
        
    # 2. Check model and config
    if not os.path.exists(model_path) or not os.path.exists(config_path):
        return None, {}, labels_dict, False
        
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        with open(config_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)
        return model, model_config, labels_dict, True
    except Exception as e:
        logging.error(f"Error loading model: {e}")
        return None, {}, labels_dict, False

# Load model resources
model, model_config, labels_dict, model_loaded = load_ocr_model()

# Sidebar Information
with st.sidebar:
    st.markdown('<div class="glass-card" style="padding: 15px;">', unsafe_allow_html=True)
    st.image("https://img.icons8.com/color/96/bangladesh.png", width=60)
    st.markdown("### **Bangla OCR System**")
    st.write("Handwritten word segmentation & character classification using Deep Learning.")
    st.markdown("---")
    
    if model_loaded:
        st.success("🤖 **Active Model**: Loaded Successfully")
        st.info(f"Model Type: `{model_config.get('best_model_name', 'CNN')}`")
        st.info(f"Classes: `{model_config.get('num_classes', 84)}` active classes")
    else:
        st.warning("⚠️ **Running in DEMO Mode**")
        st.markdown(
            "Trained model not found at `models/model.keras`. The app will use synthetic/random predictions for UI demonstration. "
            "To train a model, run:  \n`python train.py --demo`"
        )
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Canvas properties
    st.markdown('<div class="glass-card" style="padding: 15px; margin-top: 10px;">', unsafe_allow_html=True)
    st.subheader("Canvas Settings")
    stroke_width = st.slider("Stroke width", 5, 25, 12)
    stroke_color = st.color_picker("Stroke color", "#FFFFFF")
    bg_color = st.color_picker("Background color", "#0D0E15")
    st.markdown("</div>", unsafe_allow_html=True)

# Main Page Layout
st.markdown('<h1 class="app-title">Bangla Handwritten OCR</h1>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">Draw a Bangla word (multiple characters left-to-right) on the canvas below</p>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1.2])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Drawing Canvas")
    
    # Create drawable canvas
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color=bg_color,
        height=250,
        width=600,
        drawing_mode="freedraw",
        key="canvas",
        update_streamlit=True,
    )
    st.caption("✍️ Tip: Draw clearly with spaces between characters to ensure clean segmentation.")
    st.markdown('</div>', unsafe_allow_html=True)

# Word Segmentation Pipeline
def segment_word(canvas_img: np.ndarray) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """
    Splits the canvas drawing into individual characters.
    Returns: List of character segments, binarized image, and annotated canvas image.
    """
    # 1. Blend canvas image onto a solid black background to handle transparency correctly
    if canvas_img.shape[2] == 4:
        r, g, b, a = cv2.split(canvas_img)
        alpha = a.astype(float) / 255.0
        r = (r.astype(float) * alpha).astype(np.uint8)
        g = (g.astype(float) * alpha).astype(np.uint8)
        b = (b.astype(float) * alpha).astype(np.uint8)
        rgb = cv2.merge([r, g, b])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = cv2.cvtColor(canvas_img, cv2.COLOR_RGB2GRAY)
    
    # 2. Thresholding: binarize to isolate characters
    # Since we are drawing light stroke on dark background, threshold high values to 255
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    
    # 3. Morphological cleanup: close small gaps in characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh_cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 4. Contour detection: find character boundaries
    contours, _ = cv2.findContours(thresh_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter small contours/noise
    min_w, min_h = 5, 5
    valid_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= min_w and h >= min_h:
            valid_contours.append((x, y, w, h, cnt))
            
    # 5. Left-to-right sorting
    valid_contours = sorted(valid_contours, key=lambda item: item[0])
    
    segmented_chars = []
    annotated_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    
    for x, y, w, h, cnt in valid_contours:
        # Draw bounding boxes for visualization
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (239, 46, 113), 2) # magenta
        
        # 6. Character extraction
        char_crop = thresh_cleaned[y:y+h, x:x+w]
        
        # 7. Padding: center the cropped character to form a square
        max_dim = max(w, h)
        pad_y = (max_dim - h) // 2
        pad_x = (max_dim - w) // 2
        
        # Add 12% extra margin padding around characters
        margin = int(max_dim * 0.12) + 2
        char_padded = cv2.copyMakeBorder(
            char_crop, 
            pad_y + margin, pad_y + margin, 
            pad_x + margin, pad_x + margin, 
            cv2.BORDER_CONSTANT, 
            value=0
        )
        
        # 8. Resize to model input size (64x64)
        char_resized = cv2.resize(char_padded, (64, 64), interpolation=cv2.INTER_AREA)
        
        # 9. Apply Gaussian blur for smoother strokes (matches training preprocessing)
        char_blurred = cv2.GaussianBlur(char_resized, (5, 5), 1.0)
        
        # 10. Apply CLAHE for contrast enhancement (matches training preprocessing)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        char_enhanced = clahe.apply(char_blurred)
        
        # Normalization
        char_norm = char_enhanced.astype(np.float32) / 255.0
        
        segmented_chars.append({
            "image": char_enhanced,
            "input_data": char_norm,
            "bbox": (x, y, w, h)
        })
        
    return segmented_chars, thresh_cleaned, annotated_img

# Character Recognition
def predict_character(char_data: np.ndarray) -> Tuple[str, float]:
    """Predicts a single character's label and confidence score."""
    if not model_loaded:
        # Fallback Mock predictions in demo mode
        # Deterministically select label based on pixel density to feel responsive/dynamic
        density = int(np.sum(char_data) * 100)
        np.random.seed(density)
        # Select from labels (keys are strings "0" to "83")
        mock_key = str(np.random.randint(0, len(labels_dict)))
        char = labels_dict.get(mock_key, "অ")
        confidence = float(np.random.uniform(0.78, 0.96))
        return char, confidence
        
    # Get configuration info
    input_shape = model_config.get("input_shape", [64, 64, 1])
    class_idx_map = model_config.get("class_idx_map", {})
    
    # Prep dimensions
    channels = input_shape[-1]
    if channels == 3:
        # MobileNetV2 inputs require 3 channels (RGB)
        char_input = np.repeat(char_data[..., np.newaxis], 3, axis=-1)
    else:
        char_input = char_data[..., np.newaxis]
        
    char_input = np.expand_dims(char_input, axis=0)
    
    # Predict
    preds = model.predict(char_input, verbose=0)
    pred_idx = int(np.argmax(preds[0]))
    confidence = float(preds[0][pred_idx])
    
    # Debug logging
    top_5_idx = np.argsort(preds[0])[-5:][::-1]
    top_5_chars = [labels_dict.get(str(class_idx_map.get(str(i), i)), "Unknown") for i in top_5_idx]
    top_5_confs = [preds[0][i] for i in top_5_idx]
    try:
        print(f"PREDICTION DEBUG: input_min={char_data.min():.4f}, input_max={char_data.max():.4f}, input_mean={char_data.mean():.4f}")
        print(f"Top 5 predictions:")
        for rank, (char_val, conf_val) in enumerate(zip(top_5_chars, top_5_confs)):
             print(f"  {rank+1}. {char_val}: {conf_val:.4f}")
    except UnicodeEncodeError:
        try:
            print(f"PREDICTION DEBUG: input_min={char_data.min():.4f}, input_max={char_data.max():.4f}, input_mean={char_data.mean():.4f}")
            print(f"Top 5 predictions (safe encoding):")
            for rank, (char_val, conf_val) in enumerate(zip(top_5_chars, top_5_confs)):
                 safe_char = char_val.encode('ascii', errors='backslashreplace').decode('ascii')
                 print(f"  {rank+1}. {safe_char}: {conf_val:.4f}")
        except Exception:
            pass
    
    # Convert model prediction index back to absolute class label index
    # class_idx_map maps from model output index to original label index (0-83)
    abs_class_idx = class_idx_map.get(str(pred_idx), pred_idx)
    predicted_char = labels_dict.get(str(abs_class_idx), "Unknown")
    
    return predicted_char, confidence

# Action Processing
if canvas_result.image_data is not None:
    # Check if there is any drawing on the canvas
    canvas_array = np.array(canvas_result.image_data)
    has_drawing = np.sum(canvas_array[:, :, 3]) > 0 # Alpha channel > 0
    
    with col2:
        st.markdown('<div class="glass-card result-card">', unsafe_allow_html=True)
        st.subheader("Recognition Results")
        
        predict_clicked = st.button("🔮 Recognize Word", use_container_width=True)
        
        if predict_clicked:
            if not has_drawing:
                st.warning("Please draw something on the canvas first!")
            else:
                with st.spinner("Processing word segmentation..."):
                    # Process Segmentation
                    segmented_chars, thresh_img, annotated_img = segment_word(canvas_array)
                    
                    if len(segmented_chars) == 0:
                        st.error("No characters detected. Try drawing thicker strokes.")
                    else:
                        st.session_state["segmented_chars"] = segmented_chars
                        st.session_state["thresh_img"] = thresh_img
                        st.session_state["annotated_img"] = annotated_img
                        
                        # Recognize each character
                        recognized_chars = []
                        word_chars = []
                        
                        for i, char_info in enumerate(segmented_chars):
                            char_pred, char_conf = predict_character(char_info["input_data"])
                            recognized_chars.append({
                                "char": char_pred,
                                "conf": char_conf,
                                "img": char_info["image"]
                            })
                            word_chars.append(char_pred)
                            
                        st.session_state["recognized_chars"] = recognized_chars
                        st.session_state["final_word"] = "".join(word_chars)
        
        # Display Results
        if "final_word" in st.session_state:
            st.write("---")
            st.write("**Final Recognized Word:**")
            st.markdown(f'<div class="word-result" style="text-align: center;">{st.session_state["final_word"]}</div>', unsafe_allow_html=True)
            st.write(f"Detected `{len(st.session_state['recognized_chars'])}` character(s).")
        else:
            st.write("Click 'Recognize Word' to run predictions.")
            
        st.markdown('</div>', unsafe_allow_html=True)

# Display Segmented Characters and Processing Pipeline
if "recognized_chars" in st.session_state:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Segmented Characters & Predictions")
    
    # Create columns dynamically for each character
    cols = st.columns(len(st.session_state["recognized_chars"]))
    for idx, col in enumerate(cols):
        char_res = st.session_state["recognized_chars"][idx]
        with col:
            st.markdown('<div class="char-card">', unsafe_allow_html=True)
            # Display cropped image
            st.image(char_res["img"], use_container_width=True, clamp=True)
            st.markdown(f'<div class="char-badge">{char_res["char"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confidence-badge">Confidence: {char_res["conf"]:.1%}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
    st.markdown('</div>', unsafe_allow_html=True)

    # Expander for processing pipeline
    with st.expander("🔍 Show Word Segmentation Pipeline Details"):
        pcol1, pcol2, pcol3 = st.columns(3)
        with pcol1:
            st.write("**1. Original Drawing**")
            st.image(canvas_result.image_data, use_container_width=True)
        with pcol2:
            st.write("**2. Thresholded & Cleaned**")
            st.image(st.session_state["thresh_img"], use_container_width=True)
        with pcol3:
            st.write("**3. Character Bounding Boxes**")
            st.image(st.session_state["annotated_img"], use_container_width=True)
