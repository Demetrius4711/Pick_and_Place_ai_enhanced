#!/usr/bin/env python3
"""
Nimmt ein einzelnes Frame auf, erstellt verschiedene Debug-Bilder
und speichert sie in STORAGE/debug/ zum schnellen Vergleich.
"""
import os
import sys
import time
import pathlib
import numpy as np
import cv2

# Ensure project root is on sys.path so local modules can be imported
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import CODE_RED_FKT as cdf
from block_gripper import BlockDetectionPipeline

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'STORAGE', 'debug')
os.makedirs(OUT_DIR, exist_ok=True)

def capture_one_frame():
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    profile = cdf.start_pipeline(pipeline, config)
    try:
        depth_fr, color_fr = cdf.Input_Align(align, pipeline)
        if depth_fr is None or color_fr is None:
            return None, None
        depth_im, color_im = cdf.Convert_Inp_To_NP(depth_fr, color_fr)
        return depth_im, color_im
    finally:
        cdf.stop_pipeline(pipeline)


def save_debug_images(depth_im, color_im, min_depth=100, max_depth=700):
    # Color
    cv2.imwrite(os.path.join(OUT_DIR, 'color.png'), color_im)

    # Depth colormap
    depth_col = cv2.convertScaleAbs(depth_im, alpha=0.03)
    depth_cm = cv2.applyColorMap(depth_col, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(OUT_DIR, 'depth_colormap.png'), depth_cm)

    # Simple depth mask
    depth_mask = cdf.Depth_filter(min_depth, max_depth, depth_im).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(OUT_DIR, 'depth_mask.png'), depth_mask)

    # Gray (no CLAHE)
    gray = cv2.cvtColor(color_im, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(OUT_DIR, 'gray.png'), gray)

    # Canny on raw gray (no blur)
    canny = cv2.Canny(gray, 50, 150)
    cv2.imwrite(os.path.join(OUT_DIR, 'canny_raw.png'), canny)

    # Canny after current pipeline filtering (for comparison)
    try:
        from proc_pipe import img_processing
        # run filters by calling parts of CODE_RED_FKT - reuse CLAHE and BiBlur
        import CODE_RED_FKT as cdf_local
        closed = cdf_local.FillBlack(color_im)
        bb = cdf_local.BiBlur_Fkt(closed)
        med = cdf_local.MedianBlurr(bb, 3)
        clahe = cdf_local.CLAHE_Filter(med)
        gray_f = cv2.cvtColor(clahe, cv2.COLOR_BGR2GRAY)
        canny_f = cv2.Canny(gray_f, 40, 100)
        cv2.imwrite(os.path.join(OUT_DIR, 'canny_filtered.png'), canny_f)
    except Exception:
        pass


if __name__ == '__main__':
    print('Capture one frame for debugging...')
    d, c = capture_one_frame()
    if d is None or c is None:
        print('Keine Frames erhalten')
        exit(1)

    save_debug_images(d, c, min_depth=100, max_depth=800)
    print('Saved debug images to', OUT_DIR)
    for f in os.listdir(OUT_DIR):
        path = os.path.join(OUT_DIR, f)
        print(f, '-', os.path.getsize(path), 'bytes')
