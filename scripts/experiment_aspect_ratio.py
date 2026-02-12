#!/usr/bin/env python3
"""Experiment: Sweep Aspect Ratio thresholds and save overlays.

Loads contours from STORAGE/save_contours.json and the color image from STORAGE/debug/results/detection_result.png
Writes overlays to STORAGE/debug/results/aspect_experiment and a CSV summary.
"""
import os
import json
from pathlib import Path
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'STORAGE' / 'debug' / 'results'
OUTDIR = RESULTS / 'aspect_experiment'
OUTDIR.mkdir(parents=True, exist_ok=True)

contours_path = ROOT / 'STORAGE' / 'save_contours.json'
color_path = RESULTS / 'detection_result.png'

if not contours_path.exists():
    print('Keine Konturen-Datei gefunden:', contours_path)
    raise SystemExit
if not color_path.exists():
    print('Keine Farbbild-Datei gefunden:', color_path)
    raise SystemExit

with open(contours_path, 'r') as f:
    conts = json.load(f)

# convert to OpenCV contour format
contours = []
for c in conts:
    try:
        pts = np.array(c['contour'], dtype=np.int32)
        if pts.size:
            contours.append(pts)
    except Exception:
        continue

color = cv2.imread(str(color_path))

# Parameter grid
aspect_mins = [0.5, 0.75, 1.0]
aspect_maxs = [1.2, 1.5, 2.0, 3.0]
length_ratio_mins = [1.0, 1.2, 1.5]
length_ratio_maxs = [2.0, 2.5, 3.0]

summary_rows = []
for amin in aspect_mins:
    for amax in aspect_maxs:
        for lmin in length_ratio_mins:
            for lmax in length_ratio_maxs:
                overlay = color.copy()
                accepted = 0
                total = len(contours)
                for c in contours:
                    x,y,w,h = cv2.boundingRect(c)
                    aspect = float(w) / float(h) if h>0 else 0
                    long_side = max(w,h)
                    short_side = max(1, min(w,h))
                    length_ratio = float(long_side) / float(short_side)
                    # apply thresholds
                    ok = (aspect >= amin and aspect <= amax) and (length_ratio >= lmin and length_ratio <= lmax)
                    color_draw = (0,255,0) if ok else (0,0,255)
                    cv2.drawContours(overlay, [c], -1, color_draw, 2)
                    if ok:
                        accepted += 1
                fname = OUTDIR / f'aspect_{amin:.2f}_{amax:.2f}_len_{lmin:.2f}_{lmax:.2f}.png'
                cv2.imwrite(str(fname), overlay)
                summary_rows.append({'aspect_min':amin,'aspect_max':amax,'len_min':lmin,'len_max':lmax,'accepted':accepted,'total':total})

# write CSV
csv_path = OUTDIR / 'summary.csv'
with open(csv_path, 'w', newline='') as csvfile:
    fieldnames = ['aspect_min','aspect_max','len_min','len_max','accepted','total']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for r in summary_rows:
        writer.writerow(r)

print('Experiment abgeschlossen. Ergebnisse in', OUTDIR)
