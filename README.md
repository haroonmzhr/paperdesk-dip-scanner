# PaperDesk — Resolution-Independent Document Scanner & Illumination Restoration Engine

A real-time Digital Image Processing (DIP) web application built with **Python**, **OpenCV**, and **Streamlit** that rectifies skewed document photos, removes uneven lighting shadows, and restores crisp colored or binarized scans.

## Core DIP Pipeline
1. **Resolution-Invariant Proxy Scaling (`INTER_AREA`):** Normalizes input images to an 800 px proxy height while preserving aspect ratio, mapping detected vertices back to full native resolution prior to warping.
2. **Morphological Text Suppression & Canny Edge Detection:** Applies grayscale morphological closing (`17 × 17`) to suppress internal typography before Gaussian smoothing and Canny gradient extraction.
3. **CIELAB Lightness-Chroma Page Segmentation:** Penalizes chromatic deviation from neutral gray `(128, 128)` to separate white paper from colored desks or screen glare, followed by Otsu thresholding and convex-hull quadrilateral fitting.
4. **Interactive 4-Point Homography Warp:** Features a custom HTML5 bidirectional canvas allowing real-time mouse dragging of `TL`, `TR`, `BR`, and `BL` vertices before solving the $3 \times 3$ projective homography matrix.
5. **Magic Color Illumination Restoration:** Estimates the smooth background illumination field in CIELAB space via morphological closing and wide Gaussian filtering, normalizes luminance anchored to the 92nd percentile, and applies an ink-darkening tone curve with unsharp masking.
6. **Resolution-Aware Adaptive Gaussian Thresholding:** Computes a width-proportional local Gaussian threshold window for crisp monochrome output under uneven lighting.

## Local Setup & Run

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py