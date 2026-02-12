#!/usr/bin/env python3
"""Erzeuge Features für alle gefundenen Konturen (für Debugging und Filter-Tuning).

Schreibt CSV mit: id, area_px, bbox_w_px, bbox_h_px, aspect, depth_mean_mm, depth_std_mm, width_mm_est, height_mm_est
"""
import os
import json
import csv
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / 'STORAGE' / 'debug' / 'results'
CONT_PATH = PROJECT_ROOT / 'STORAGE' / 'save_contours.json'
DEPTH_RAW = RESULTS / 'depth_raw.npy'
COLOR = RESULTS / 'color.png'
OUT_CSV = RESULTS / 'debug_contour_features.csv'

if not COLOR.exists():
    print('No color image', COLOR)
    raise SystemExit

color = cv2.imread(str(COLOR))
depth = None
if DEPTH_RAW.exists():
    depth = np.load(str(DEPTH_RAW))
else:
    # try to reconstruct from colormap heuristically
    depth = np.full((color.shape[0], color.shape[1]), 650, dtype=np.uint16)

# load contours if available, else detect anew
contours = []
if CONT_PATH.exists():
    with open(CONT_PATH) as f:
        try:
            conts = json.load(f)
            for c in conts:
                pts = np.array(c['contour'], dtype=np.int32)
                if pts.size:
                    contours.append(pts)
        except Exception:
            pass

if not contours:
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 120)
    cnts,_ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = cnts

# Prepare CSV
with open(OUT_CSV, 'w', newline='') as csvfile:
    fieldnames = ['id','area_px','bbox_w_px','bbox_h_px','aspect','depth_mean_mm','depth_std_mm','est_w_mm','est_h_mm','centroid_x','centroid_y']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for i, c in enumerate(contours):
        area = int(cv2.contourArea(c))
        x,y,w,h = cv2.boundingRect(c)
        aspect = float(w)/float(h) if h>0 else 0
        # depth stats inside contour (in mm)
        mask = np.zeros(depth.shape, dtype=np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        depths = depth[mask==255]
        if depths.size>0:
            depth_mean = float(np.mean(depths))
            depth_std = float(np.std(depths))
        else:
            depth_mean = 0.0
            depth_std = 0.0
        # Estimate physical size in mm: width_mm ~ w_px * depth_mm / fx
        # Load calibration
        try:
            from coord_calc import CoordinateConverter
            calib = CoordinateConverter().calibration
            est_w_mm = w * depth_mean / calib.fx
            est_h_mm = h * depth_mean / calib.fy
        except Exception:
            est_w_mm = 0.0
            est_h_mm = 0.0

        M = cv2.moments(c)
        if M.get('m00',0)!=0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
        else:
            cx,cy = x+w//2, y+h//2

        writer.writerow({'id':i,'area_px':area,'bbox_w_px':w,'bbox_h_px':h,'aspect':aspect,'depth_mean_mm':depth_mean,'depth_std_mm':depth_std,'est_w_mm':est_w_mm,'est_h_mm':est_h_mm,'centroid_x':cx,'centroid_y':cy})

print('Wrote', OUT_CSV)
