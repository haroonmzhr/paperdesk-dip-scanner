import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image_upright(file_buffer) -> np.ndarray:
    pil_img = Image.open(file_buffer)
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def generate_synthetic_sample(kind: str = "receipt") -> np.ndarray:
    canvas = np.full((900, 1200, 3), (45, 50, 58), dtype=np.uint8)
    doc_w, doc_h = (520, 760) if kind == "receipt" else (760, 540)
    page = np.full((doc_h, doc_w, 3), 245, dtype=np.uint8)
    cv2.rectangle(page, (30, 25), (doc_w - 30, 88), (180, 60, 25), -1)
    cv2.putText(page, "DIP DOCUMENT SCANNER DEMO", (55, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(page, "1. LAB Paper Segmentation + Edge Refinement", (45, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    cv2.putText(page, "2. 4-Point Homography Perspective Warp", (45, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    cv2.putText(page, "3. Illumination Division + Levels Stretch", (45, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    cv2.putText(page, "4. Adaptive Gaussian Binarization", (45, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)

    src_pts = np.array([[0, 0], [doc_w - 1, 0], [doc_w - 1, doc_h - 1], [0, doc_h - 1]], dtype=np.float32)
    dst_pts = np.array([[290, 110], [930, 165], [1010, 815], [210, 770]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_page = cv2.warpPerspective(page, M, (1200, 900))
    mask = cv2.warpPerspective(np.full((doc_h, doc_w), 255, dtype=np.uint8), M, (1200, 900))
    canvas[mask > 0] = warped_page[mask > 0]

    grad_x = np.linspace(1.05, 0.60, 1200, dtype=np.float32)
    grad_y = np.linspace(1.02, 0.70, 900, dtype=np.float32)
    return np.clip(canvas.astype(np.float32) * np.outer(grad_y, grad_x)[:, :, None], 0, 255).astype(np.uint8)


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-Left
    rect[2] = pts[np.argmax(s)]  # Bottom-Right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-Right
    rect[3] = pts[np.argmax(diff)]  # Bottom-Left
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    max_width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)), 1)
    max_height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)), 1)
    dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (max_width, max_height))


def extract_quad_from_contour(cnt: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps_mult in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
        approx = cv2.approxPolyDP(hull, eps_mult * peri, True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2).astype("float32"))
    pts = hull.reshape(-1, 2).astype("float32")
    if len(pts) >= 4:
        return order_points(pts)
    return None


def detect_initial_corners(image_bgr: np.ndarray, canny_low: int = 50, canny_high: int = 150) -> tuple[np.ndarray, bool, np.ndarray]:
    """
    Detects the 4 page corners in normalized [0..1] coordinates: [TL, TR, BR, BL].
    Combines CIELAB lightness + color-neutrality suppression so bright background glare doesn't bleed into the page.
    """
    orig_h, orig_w = image_bgr.shape[:2]
    proxy_target_h = 800.0
    scale_ratio = orig_h / proxy_target_h
    proxy_w = max(int(round(orig_w / scale_ratio)), 1)
    proxy_h = int(proxy_target_h)
    proxy_bgr = cv2.resize(image_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)

    # Suppress text inside page before edge/region analysis
    closed_bgr = cv2.morphologyEx(proxy_bgr, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8), iterations=2)
    blurred_bgr = cv2.GaussianBlur(closed_bgr, (9, 9), 0)

    # Visual edge map for Stage 2
    gray_blur = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_blur, canny_low, canny_high)
    closed_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)

    # CIELAB segmentation: penalize strong blue/colored screen glare on the b-channel
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    chroma_penalty = np.abs(a_chan.astype(np.float32) - 128.0) + np.abs(b_chan.astype(np.float32) - 128.0)
    paper_score = np.clip(l_chan.astype(np.float32) - 0.8 * chroma_penalty, 0, 255).astype(np.uint8)

    _, page_mask = cv2.threshold(paper_score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    center_patch = page_mask[proxy_h // 3 : 2 * proxy_h // 3, proxy_w // 3 : 2 * proxy_w // 3]
    if np.mean(center_patch) < 127:
        page_mask = cv2.bitwise_not(page_mask)

    # Erode slightly first to sever thin bridges to background highlights, then close page interior
    page_mask = cv2.erode(page_mask, np.ones((13, 13), np.uint8), iterations=2)
    page_mask = cv2.dilate(page_mask, np.ones((13, 13), np.uint8), iterations=2)
    page_mask = cv2.morphologyEx(page_mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8), iterations=2)

    contours, _ = cv2.findContours(page_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    proxy_area = proxy_w * proxy_h

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 0.15 * proxy_area <= area <= 0.94 * proxy_area:
            quad_proxy = extract_quad_from_contour(cnt)
            if quad_proxy is not None:
                norm_quad = np.column_stack([
                    np.clip(quad_proxy[:, 0] / proxy_w, 0.0, 1.0),
                    np.clip(quad_proxy[:, 1] / proxy_h, 0.0, 1.0),
                ]).astype("float32")
                return norm_quad, True, closed_edges

    # Default full-frame corners if no inner page border found
    default_norm = np.array([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]], dtype="float32")
    return default_norm, False, closed_edges

def enhance_magic_color(warped_bgr: np.ndarray, contrast_boost: float = 2.0, sharpen_strength: float = 0.4) -> np.ndarray:
    """
    High-Detail CamScanner 'Magic Color' Engine:
    1. Preserves 100% of fine 1px text strokes (no pre-blurring).
    2. Estimates smooth paper illumination via large Morphological Closing + Gaussian Low-Pass Filter.
    3. Normalizes illumination anchored to the page's 90th-percentile white point (removes shadows without blowing out photos).
    4. Applies an Ink-Darkening Gamma/S-Curve + Unsharp Masking in CIELAB space so fine text becomes darker and sharper.
    """
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_float = l.astype(np.float32)

    # 1. Estimate ONLY the broad shadow field (large kernel ignores all text & illustrations)
    h, w = l.shape
    morph_k = max(int(round(min(h, w) * 0.045)) | 1, 25)
    blur_k = max(int(round(min(h, w) * 0.18)) | 1, 61)
    closed_l = cv2.morphologyEx(l, cv2.MORPH_CLOSE, np.ones((morph_k, morph_k), np.uint8))
    bg_l = cv2.GaussianBlur(closed_l, (blur_k, blur_k), 0).astype(np.float32)

    # 2. Illumination Division anchored to the paper's true white level (92nd percentile)
    ratio = l_float / np.maximum(bg_l, 1.0)
    paper_white = np.percentile(ratio, 92)
    l_flat = np.clip((ratio / max(paper_white, 0.5)) * 252.0, 0, 255)

    # 3. Ink-Darkening Tone Curve (darkens mid-tones/text while keeping clean white paper at 252-255)
    # contrast_boost (0.5 to 4.0) maps to gamma (1.15 to 2.2) on normalized [0..1] luminance
    gamma = 1.05 + (contrast_boost * 0.30)
    norm_01 = l_flat / 255.0
    # Protect bright paper (>0.92) while deepening ink strokes (<0.85)
    l_curved = np.where(
        norm_01 > 0.92,
        245.0 + ((norm_01 - 0.92) / 0.08) * 10.0,
        (np.power(norm_01 / 0.92, gamma) * 245.0),
    )
    l_curved = np.clip(l_curved, 0, 255).astype(np.uint8)

    # 4. Crisp Multi-Radius Unsharp Masking (sharpens fine Urdu/English strokes without noise)
    effective_sharp = max(sharpen_strength, 0.35) * 1.4
    blur_fine = cv2.GaussianBlur(l_curved, (0, 0), 1.0)
    l_sharp = cv2.addWeighted(l_curved, 1.0 + effective_sharp, blur_fine, -effective_sharp, 0)

    # 5. Balanced Color Vibrance on CIELAB a/b channels (keeps colored headers & photos natural)
    sat_factor = 1.22
    a_clean = np.clip(128.0 + (a.astype(np.float32) - 128.0) * sat_factor, 0, 255).astype(np.uint8)
    b_clean = np.clip(128.0 + (b.astype(np.float32) - 128.0) * sat_factor, 0, 255).astype(np.uint8)

    return cv2.cvtColor(cv2.merge([l_sharp, a_clean, b_clean]), cv2.COLOR_LAB2BGR)

def run_warp_and_enhance(
    image_bgr: np.ndarray,
    corners_norm: np.ndarray,
    closed_edges: np.ndarray,
    block_ratio: float = 0.035,
    c_constant: int = 15,
    contrast_boost: float = 2.0,
    sharpen_strength: float = 0.4,
) -> dict:
    orig_h, orig_w = image_bgr.shape[:2]

    # Draw live interactive polygon overlay on Stage 3 preview
    proxy_h = 800
    scale_ratio = orig_h / float(proxy_h)
    proxy_w = max(int(round(orig_w / scale_ratio)), 1)
    contour_overlay = cv2.resize(image_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)

    pts_full = np.column_stack([corners_norm[:, 0] * orig_w, corners_norm[:, 1] * orig_h]).astype("float32")
    pts_proxy = (pts_full / scale_ratio).astype(np.int32)

    cv2.polylines(contour_overlay, [pts_proxy.reshape(-1, 1, 2)], True, (0, 255, 120), 4)
    corner_labels = ["TL", "TR", "BR", "BL"]
    for idx, pt in enumerate(pts_proxy):
        cv2.circle(contour_overlay, tuple(pt), 11, (255, 40, 120), -1)
        cv2.putText(contour_overlay, corner_labels[idx], (pt[0] + 10, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    warped_bgr = four_point_transform(image_bgr, pts_full)
    magic_color_bgr = enhance_magic_color(warped_bgr, contrast_boost=contrast_boost, sharpen_strength=sharpen_strength)

    clean_gray = cv2.cvtColor(magic_color_bgr, cv2.COLOR_BGR2GRAY)
    clean_gray = cv2.GaussianBlur(clean_gray, (5, 5), 0)
    adaptive_block = max(int(round(clean_gray.shape[1] * block_ratio)) | 1, 15)

    scanned_bw = cv2.adaptiveThreshold(
        clean_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        adaptive_block,
        max(c_constant, 12),
    )

    return {
        "original_bgr": image_bgr,
        "edges": closed_edges,
        "contour_overlay": contour_overlay,
        "warped_bgr": warped_bgr,
        "magic_color_bgr": magic_color_bgr,
        "scanned_bw": scanned_bw,
        "orig_dims": (orig_w, orig_h),
        "warped_dims": (warped_bgr.shape[1], warped_bgr.shape[0]),
        "adaptive_block": adaptive_block,
    }