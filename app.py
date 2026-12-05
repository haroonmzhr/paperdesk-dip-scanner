import base64
import io
import os
import time
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from processor import (
    detect_initial_corners,
    generate_synthetic_sample,
    load_image_upright,
    run_warp_and_enhance,
)

st.set_page_config(
    page_title="PaperDesk • Document Restoration Studio",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Tactile Paper-Craft & Minimalist Studio CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1f2421;
    }

    .stApp {
        background-color: #f7f5f0;
        background-image: radial-gradient(#dcd7ca 0.75px, transparent 0.75px);
        background-size: 20px 20px;
    }

    /* Warm Welcome Header */
    .desk-header {
        background: #ffffff;
        border: 1px solid #e4dfd3;
        border-radius: 18px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 20px rgba(31, 36, 33, 0.04);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }

    .desk-title {
        font-family: 'Fraunces', serif;
        font-size: 1.85rem;
        font-weight: 700;
        color: #1f2421;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .desk-title span {
        color: #d95d39;
    }

    .desk-greeting {
        color: #5c635e;
        font-size: 0.92rem;
        margin-top: 0.25rem;
    }

    .status-chip {
        background: #eef4f0;
        color: #2d6a4f;
        border: 1px solid #cce0d4;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #2d6a4f;
        border-radius: 50%;
        display: inline-block;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(45, 106, 79, 0.5); }
        70% { box-shadow: 0 0 0 7px rgba(45, 106, 79, 0); }
        100% { box-shadow: 0 0 0 0 rgba(45, 106, 79, 0); }
    }

    /* Clean Tactile Stat Cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4dfd3;
        border-radius: 14px;
        padding: 0.8rem 1.1rem;
        box-shadow: 0 2px 10px rgba(31, 36, 33, 0.03);
        transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
    }

    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: #d95d39;
        box-shadow: 0 6px 18px rgba(217, 93, 57, 0.08);
    }

    /* Stage Labels */
    .step-label {
        font-size: 0.84rem;
        font-weight: 700;
        color: #3d4440;
        background: #ffffff;
        border: 1px solid #e4dfd3;
        border-left: 4px solid #d95d39;
        padding: 0.4rem 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .step-label.output {
        border-left-color: #2d6a4f;
    }

    .step-tag {
        font-size: 0.72rem;
        font-weight: 600;
        color: #7a807c;
        background: #f4f1ea;
        padding: 0.12rem 0.48rem;
        border-radius: 6px;
    }

    /* Framed Images */
    div[data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #dfd9cc;
        background: #ffffff;
        padding: 4px;
        box-shadow: 0 6px 18px rgba(31, 36, 33, 0.06);
        transition: transform 0.2s ease;
    }

    div[data-testid="stImage"] img:hover {
        transform: scale(1.01);
    }

    /* Sidebar Refinement */
    section[data-testid="stSidebar"] {
        background-color: #efece4;
        border-right: 1px solid #e0dad0;
    }

    /* Warm Terracotta Action Button */
    div.stDownloadButton > button {
        background-color: #d95d39;
        color: #ffffff;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.3rem;
        box-shadow: 0 4px 12px rgba(217, 93, 57, 0.25);
        transition: all 0.2s ease;
    }

    div.stDownloadButton > button:hover {
        background-color: #c24d2b;
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(217, 93, 57, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Register interactive drag canvas component
_COMPONENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corner_drag")
interactive_corner_canvas = components.declare_component("interactive_corner_canvas", path=_COMPONENT_DIR)


def encode_preview_b64(image_bgr: np.ndarray, max_h: int = 650) -> str:
    h, w = image_bgr.shape[:2]
    scale = max_h / float(h)
    resized = cv2.resize(image_bgr, (max(int(w * scale), 1), max_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""
    return f"data:image/jpeg;base64,{b64}"


# --- Friendly Welcome Banner ---
st.markdown(
    """
    <div class="desk-header">
        <div>
            <h1 class="desk-title">PaperDesk<span>.</span></h1>
            <div class="desk-greeting">Drop any skewed page, receipt, or handwritten note — drag the corners and restore it live.</div>
        </div>
        <div class="status-chip">
            <span class="pulse-dot"></span> Live DIP Engine Ready
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Clean, Human-Friendly Controls ---
with st.sidebar:
    st.markdown("### 1. Choose a Document")
    source_mode = st.radio(
        "Source",
        ["Upload Photo", "Sample: Skewed Receipt", "Sample: Lab Notes"],
        label_visibility="collapsed",
    )

    uploaded_file = None
    if source_mode == "Upload Photo":
        uploaded_file = st.file_uploader("JPG, PNG, or WEBP", type=["jpg", "jpeg", "png", "webp"])

    st.divider()
    st.markdown("### 2. Scan Look & Feel")
    preset = st.segmented_control(
        "Preset",
        ["Natural", "Crisp Ink", "Low Light"],
        default="Natural",
        label_visibility="collapsed",
    )
    if preset == "Crisp Ink":
        def_contrast, def_sharp, def_block, def_c = 2.5, 0.65, 0.03, 18
    elif preset == "Low Light":
        def_contrast, def_sharp, def_block, def_c = 2.8, 0.75, 0.04, 12
    else:
        def_contrast, def_sharp, def_block, def_c = 2.0, 0.4, 0.035, 15

    canny_low = st.slider("Edge Sensitivity (Low)", 10, 150, 50, 5)
    canny_high = st.slider("Edge Sensitivity (High)", 80, 300, 150, 10)

# --- Load Active Image ---
if source_mode == "Upload Photo":
    if uploaded_file is not None:
        image_bgr = load_image_upright(uploaded_file)
        image_id = f"{uploaded_file.name}_{uploaded_file.size}_{canny_low}_{canny_high}"
    else:
        st.info("Welcome to PaperDesk! Upload a photo of a page on the left—or click **Sample: Skewed Receipt** to try it right away.")
        st.stop()
elif source_mode == "Sample: Skewed Receipt":
    image_bgr = generate_synthetic_sample("receipt")
    image_id = f"sample_receipt_{canny_low}_{canny_high}"
else:
    image_bgr = generate_synthetic_sample("notes")
    image_id = f"sample_notes_{canny_low}_{canny_high}"

# --- Run Auto-Detection When Image Changes ---
if "last_image_id" not in st.session_state or st.session_state.last_image_id != image_id:
    auto_corners, auto_found, closed_edges = detect_initial_corners(image_bgr, canny_low, canny_high)
    st.session_state.last_image_id = image_id
    st.session_state.auto_found = auto_found
    st.session_state.closed_edges = closed_edges
    st.session_state.preview_b64 = encode_preview_b64(image_bgr)
    st.session_state.corners = auto_corners.tolist()

# --- Sidebar: Corner Reset & Fine Controls ---
with st.sidebar:
    st.divider()
    st.markdown("### 3. Page Corners")
    st.caption("Grab and drag the 4 handles directly on the photo, or reset:")

    if st.button("Reset Auto-Detected Corners", use_container_width=True):
        auto_corners, auto_found, closed_edges = detect_initial_corners(image_bgr, canny_low, canny_high)
        st.session_state.auto_found = auto_found
        st.session_state.closed_edges = closed_edges
        st.session_state.corners = auto_corners.tolist()
        st.rerun()

    with st.expander("Fine-Tune Parameters", expanded=False):
        contrast_boost = st.slider("Ink Darkness (Gamma)", 0.5, 4.0, def_contrast, 0.25)
        sharpen_strength = st.slider("Stroke Sharpening", 0.0, 1.5, def_sharp, 0.1)
        block_ratio = st.slider("Adaptive Window (%)", 0.01, 0.08, def_block, 0.005)
        c_constant = st.slider("B&W Offset (C)", 5, 25, def_c, 1)

        pts = st.session_state.corners
        c1, c2 = st.columns(2)
        tl_x = c1.number_input("TL X", 0.0, 1.0, float(pts[0][0]), 0.01, format="%.2f")
        tl_y = c2.number_input("TL Y", 0.0, 1.0, float(pts[0][1]), 0.01, format="%.2f")
        tr_x = c1.number_input("TR X", 0.0, 1.0, float(pts[1][0]), 0.01, format="%.2f")
        tr_y = c2.number_input("TR Y", 0.0, 1.0, float(pts[1][1]), 0.01, format="%.2f")
        bl_x = c1.number_input("BL X", 0.0, 1.0, float(pts[3][0]), 0.01, format="%.2f")
        bl_y = c2.number_input("BL Y", 0.0, 1.0, float(pts[3][1]), 0.01, format="%.2f")
        br_x = c1.number_input("BR X", 0.0, 1.0, float(pts[2][0]), 0.01, format="%.2f")
        br_y = c2.number_input("BR Y", 0.0, 1.0, float(pts[2][1]), 0.01, format="%.2f")

        typed_corners = [[tl_x, tl_y], [tr_x, tr_y], [br_x, br_y], [bl_x, bl_y]]
        if typed_corners != st.session_state.corners:
            st.session_state.corners = typed_corners

# --- Execute Timed DIP Pipeline ---
t0 = time.perf_counter()
live_corners = np.array(st.session_state.corners, dtype=np.float32)
results = run_warp_and_enhance(
    image_bgr=image_bgr,
    corners_norm=live_corners,
    closed_edges=st.session_state.closed_edges,
    block_ratio=block_ratio,
    c_constant=c_constant,
    contrast_boost=contrast_boost,
    sharpen_strength=sharpen_strength,
)
elapsed_ms = (time.perf_counter() - t0) * 1000.0

# --- Minimalist Telemetry Strip ---
m1, m2, m3, m4 = st.columns(4)
orig_w, orig_h = results["orig_dims"]
warp_w, warp_h = results["warped_dims"]

m1.metric("Original Size", f"{orig_w} × {orig_h}")
m2.metric("Cropped Page", f"{warp_w} × {warp_h}")
m3.metric("Local Window", f"{results['adaptive_block']} px")
m4.metric("Render Speed", f"{elapsed_ms:.0f} ms")

st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

# --- Reactive Workspace Tabs ---
tab_studio, tab_pipeline = st.tabs(["Interactive Crop & Scan Studio", "Full 6-Stage DIP Breakdown"])

with tab_studio:
    col_left, col_mid, col_right = st.columns([1.05, 1, 1])

    with col_left:
        st.markdown('<div class="step-label">1. Drag Page Corners <span class="step-tag">Interactive</span></div>', unsafe_allow_html=True)
        dragged_pts = interactive_corner_canvas(
            img_b64=st.session_state.preview_b64,
            corners=st.session_state.corners,
            key=f"drag_studio_{image_id}",
        )
        if dragged_pts is not None and dragged_pts != st.session_state.corners:
            st.session_state.corners = dragged_pts
            st.rerun()

    with col_mid:
        st.markdown('<div class="step-label output">2. Magic Color Scan <span class="step-tag">CIELAB Norm</span></div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(results["magic_color_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_right:
        st.markdown('<div class="step-label output">3. Clean B&W Scan <span class="step-tag">Adaptive</span></div>', unsafe_allow_html=True)
        st.image(results["scanned_bw"], use_container_width=True)

with tab_pipeline:
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        st.markdown('<div class="step-label">Stage 1 • Input Frame <span class="step-tag">RGB</span></div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(results["original_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)

    with r1_c2:
        st.markdown('<div class="step-label">Stage 2 • Edge Map <span class="step-tag">Canny + Close</span></div>', unsafe_allow_html=True)
        st.image(results["edges"], use_container_width=True)

    with r1_c3:
        st.markdown('<div class="step-label">Stage 3 • Corner Mesh <span class="step-tag">4 Vertices</span></div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(results["contour_overlay"], cv2.COLOR_BGR2RGB), use_container_width=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        st.markdown('<div class="step-label output">Stage 4 • Perspective Warp <span class="step-tag">Homography</span></div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(results["warped_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)

    with r2_c2:
        st.markdown('<div class="step-label output">Stage 5 • Magic Color <span class="step-tag">Shadow-Free</span></div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(results["magic_color_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)

    with r2_c3:
        st.markdown('<div class="step-label output">Stage 6 • B&W Scan <span class="step-tag">Binarized</span></div>', unsafe_allow_html=True)
        st.image(results["scanned_bw"], use_container_width=True)

# --- Clean Export Bar ---
st.divider()
ex1, ex2 = st.columns([3, 1])
with ex1:
    export_mode = st.radio(
        "Download format:",
        ["Magic Color Scan (Full RGB)", "B&W Document Scan (Crisp Text)", "Raw Perspective Crop"],
        horizontal=True,
    )

if export_mode == "Magic Color Scan (Full RGB)":
    export_rgb = cv2.cvtColor(results["magic_color_bgr"], cv2.COLOR_BGR2RGB)
elif export_mode == "B&W Document Scan (Crisp Text)":
    export_rgb = results["scanned_bw"]
else:
    export_rgb = cv2.cvtColor(results["warped_bgr"], cv2.COLOR_BGR2RGB)

buf = io.BytesIO()
Image.fromarray(export_rgb).save(buf, format="PNG")

with ex2:
    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
    st.download_button(
        label="Save Scanned PNG",
        data=buf.getvalue(),
        file_name="paperdesk_scan.png",
        mime="image/png",
        use_container_width=True,
    )