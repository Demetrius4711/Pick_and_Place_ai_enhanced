#!/usr/bin/env python3
"""Interactive filter UI for reviewing detection results and tuning parameters.

Usage: python3 scripts/filters_ui.py

- Loads images from STORAGE/debug/results (color + depth + masks)
- Shows overlay of detected contours and scores
- Trackbars to adjust min_area, min_solidity, aspect ratio, length_ratio, min_saturation, overlap thresholds
- Keys: n/p to navigate images, s to save current parameters to filters_config.json, q to quit
"""
import cv2
import os
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
import sys
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from CODE_RED_FKT import find_contours, analysze_contour
from proc_pipe import img_processing

RESULTS_DIR = Path(PROJECT_ROOT) / 'STORAGE' / 'debug' / 'results'
img_files = sorted(list(RESULTS_DIR.glob('*.png')))

if not img_files:
    print('No result images found in', RESULTS_DIR)
    raise SystemExit

# Default parameters
params = {
    'min_area': 1000,
    'min_solidity': 72,   # as percent (0-100)
    'min_extent': 45,     # percent
    'aspect_min': 50,     # scaled by 100
    'aspect_max': 200,
    'length_ratio_min': 100, # scaled by 100 (1.0)
    'length_ratio_max': 310, # 3.1:1
    'min_saturation': 30,
    'overlap_pixels': 200,
    'overlap_ratio': 30,
    'min_width_mm': 10,
    'max_width_mm': 200,
    'min_height_mm': 10,
    'max_height_mm': 200
}

CONFIG_PATH = RESULTS_DIR / 'filters_config.json'
if CONFIG_PATH.exists():
    try:
        params.update(json.load(open(CONFIG_PATH)))
    except Exception:
        pass

# Trackbar callbacks
def nothing(x):
    pass

cv2.namedWindow('Filter-UI', cv2.WINDOW_NORMAL)
cv2.createTrackbar('min_area', 'Filter-UI', params['min_area'], 20000, nothing)
cv2.createTrackbar('min_solidity', 'Filter-UI', params['min_solidity'], 100, nothing)
cv2.createTrackbar('min_extent', 'Filter-UI', params['min_extent'], 100, nothing)
cv2.createTrackbar('aspect_min', 'Filter-UI', params['aspect_min'], 500, nothing)
cv2.createTrackbar('aspect_max', 'Filter-UI', params['aspect_max'], 500, nothing)
cv2.createTrackbar('length_ratio_min', 'Filter-UI', params['length_ratio_min'], 500, nothing)
cv2.createTrackbar('length_ratio_max', 'Filter-UI', params['length_ratio_max'], 1000, nothing) # extend max to 10.0 (scaled)
cv2.createTrackbar('min_saturation', 'Filter-UI', params['min_saturation'], 255, nothing)
cv2.createTrackbar('overlap_pixels', 'Filter-UI', params['overlap_pixels'], 5000, nothing)
cv2.createTrackbar('overlap_ratio%', 'Filter-UI', params['overlap_ratio'], 100, nothing)
cv2.createTrackbar('min_width_mm', 'Filter-UI', params['min_width_mm'], 1000, nothing)
cv2.createTrackbar('max_width_mm', 'Filter-UI', params['max_width_mm'], 2000, nothing)
cv2.createTrackbar('min_height_mm', 'Filter-UI', params['min_height_mm'], 1000, nothing)
cv2.createTrackbar('max_height_mm', 'Filter-UI', params['max_height_mm'], 2000, nothing)

idx = 0
while True:
    img_path = None
    # Prefer detection_result.png or pick by index
    candidate = RESULTS_DIR / 'detection_result.png'
    if candidate.exists():
        img_path = candidate
    else:
        img_path = img_files[idx % len(img_files)]

    color = cv2.imread(str(img_path))
    if color is None:
        print('Could not read', img_path)
        break

    # Try loading depth and mask
    depth_path = RESULTS_DIR / 'depth_colormap.png'
    mask_path = RESULTS_DIR / 'height_mask.png'
    depth_vis = cv2.imread(str(depth_path)) if depth_path.exists() else None
    mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None)

    # Get parameters from trackbars
    min_area = cv2.getTrackbarPos('min_area', 'Filter-UI')
    min_solidity = cv2.getTrackbarPos('min_solidity', 'Filter-UI') / 100.0
    min_extent = cv2.getTrackbarPos('min_extent', 'Filter-UI') / 100.0
    aspect_min = cv2.getTrackbarPos('aspect_min', 'Filter-UI') / 100.0
    aspect_max = cv2.getTrackbarPos('aspect_max', 'Filter-UI') / 100.0
    length_ratio_min = cv2.getTrackbarPos('length_ratio_min', 'Filter-UI') / 100.0
    length_ratio_max = cv2.getTrackbarPos('length_ratio_max', 'Filter-UI') / 100.0
    min_saturation = cv2.getTrackbarPos('min_saturation', 'Filter-UI')
    overlap_pixels = cv2.getTrackbarPos('overlap_pixels', 'Filter-UI')
    overlap_ratio = cv2.getTrackbarPos('overlap_ratio%', 'Filter-UI') / 100.0
    min_width_mm = cv2.getTrackbarPos('min_width_mm', 'Filter-UI')
    max_width_mm = cv2.getTrackbarPos('max_width_mm', 'Filter-UI')
    min_height_mm = cv2.getTrackbarPos('min_height_mm', 'Filter-UI')
    max_height_mm = cv2.getTrackbarPos('max_height_mm', 'Filter-UI')

    # Detect contours from edges
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 120)
    contours = find_contours(edges)

    # Pre-filter and scoring via analysze_contour
    contours_prefilter = contours
    contours_filtered = analysze_contour(contours_prefilter, min_area=min_area, min_solidity=min_solidity, min_extent=min_extent, aspect_ratio_range=(aspect_min, aspect_max), length_ratio_range=(length_ratio_min, length_ratio_max), min_saturation=min_saturation, color_image=color)

    # Overlay
    overlay = color.copy()
    for c in contours_prefilter:
        cv2.drawContours(overlay, [c], -1, (128,128,128), 1)

    for c in contours_filtered:
        M = cv2.moments(c)
        if M.get('m00',0) != 0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
        else:
            cx, cy = 0, 0
        cv2.drawContours(overlay, [c], -1, (0,255,0), 2)
        cv2.putText(overlay, 'BLOCK', (cx-10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # Compose display image
    top = overlay
    if depth_vis is not None:
        right = cv2.resize(depth_vis, (int(depth_vis.shape[1]*0.5), int(depth_vis.shape[0]*0.5)))
        combined_view = np.hstack([cv2.resize(top, (top.shape[1], top.shape[0])), cv2.copyMakeBorder(right, 0, top.shape[0]-right.shape[0], 0, 0, cv2.BORDER_CONSTANT)])
    else:
        combined_view = top

    # Show mask separately
    if mask is not None:
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.imshow('Mask', mask_vis)

    cv2.imshow('Filter-UI', combined_view)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('n'):
        idx += 1
    elif key == ord('p'):
        idx -= 1
    elif key == ord('s'):
        # save params
        save_params = {
            'min_area': min_area,
            'min_solidity': min_solidity,
            'min_extent': min_extent,
            'aspect_min': aspect_min,
            'aspect_max': aspect_max,
            'length_ratio_min': length_ratio_min,
            'length_ratio_max': length_ratio_max,
            'min_saturation': min_saturation,
            'overlap_pixels': overlap_pixels,
            'overlap_ratio': overlap_ratio
        }
        with open(CONFIG_PATH, 'w') as f:
            json.dump(save_params, f, indent=2)
        print('Saved params to', CONFIG_PATH)

cv2.destroyAllWindows()
