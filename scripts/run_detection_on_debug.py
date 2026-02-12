#!/usr/bin/env python3
"""Run detection pipeline on saved debug images and store outputs for inspection."""
import os
import sys
import cv2
import numpy as np
# ensure project root in path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from proc_pipe import img_processing

DEBUG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'STORAGE', 'debug')
OUT_DIR = os.path.join(DEBUG_DIR, 'results')
os.makedirs(OUT_DIR, exist_ok=True)

color_path = os.path.join(DEBUG_DIR, 'color.png')
depth_mask_path = os.path.join(DEBUG_DIR, 'depth_mask.png')

if not os.path.exists(color_path):
    print('color.png nicht gefunden in', DEBUG_DIR)
    raise SystemExit(1)

color = cv2.imread(color_path)
if os.path.exists(depth_mask_path):
    depth_mask_img = cv2.imread(depth_mask_path, cv2.IMREAD_UNCHANGED)
    # normalize mask to binary
    if depth_mask_img is None:
        depth_mask = None
    else:
        if len(depth_mask_img.shape) == 3:
            depth_mask_gray = cv2.cvtColor(depth_mask_img, cv2.COLOR_BGR2GRAY)
        else:
            depth_mask_gray = depth_mask_img
        _, depth_mask = cv2.threshold(depth_mask_gray, 1, 255, cv2.THRESH_BINARY)
else:
    depth_mask = None

print('Starte Verarbeitung...')
result_img = img_processing(color, depth_image=None, depth_mask=depth_mask)

# Save some outputs
out_path = os.path.join(OUT_DIR, 'detection_result.png')
cv2.imwrite(out_path, result_img)
print('Ergebnis gespeichert:', out_path)

# Also save mask visualizations
if depth_mask is not None:
    mask_vis = (depth_mask.astype(np.uint8))
    cv2.imwrite(os.path.join(OUT_DIR, 'depth_mask_used.png'), mask_vis)
    print('Depth-mask gespeichert')

print('Fertig')
