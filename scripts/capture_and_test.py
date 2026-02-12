#!/usr/bin/env python3
"""Nehmt ein Testbild von der aktuellen Kamera-Position auf und führt die Erkennung durch.

Speichert Debug-Ausgaben in STORAGE/debug/results:
 - color.png, depth_colormap.png, depth_raw.npy, height_mask.png, detection_result.png

Usage:
  python3 scripts/capture_and_test.py
"""

import os
import sys
import cv2
import numpy as np
import time

# ensure project root is importable when running from scripts/
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from CODE_RED_FKT import Cam_Config, Input_Align, Convert_Inp_To_NP, Depth_filter
from proc_pipe import img_processing
from block_gripper import BlockDetectionPipeline

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
os.makedirs(OUT_DIR, exist_ok=True)

print('Starte Capture & Test...')

# Versuche echte Kamera zu verwenden
try:
    pipeline, config = Cam_Config()
    align = None
    try:
        align = __import__('CODE_RED_FKT').create_align_objekt()
    except Exception:
        pass

    print('Warte kurz auf Frames...')
    time.sleep(0.5)
    depth_frame, color_frame = Input_Align(align, pipeline)
    # Stoppe sofort die Pipeline
    try:
        __import__('CODE_RED_FKT').stop_pipeline(pipeline)
    except Exception:
        pass

    if depth_frame is None or color_frame is None:
        raise RuntimeError('Keine Frames erhalten')

    depth_image, color_image = Convert_Inp_To_NP(depth_frame, color_frame)
    if depth_image is None or color_image is None:
        raise RuntimeError('Konvertierung fehlgeschlagen')

    print('Bild aufgenommen (echte Kamera).')
except Exception as e:
    print(f'Keine RealSense / Fehler beim Aufnehmen: {e}')
    # Fallback: versuche vorhandene Debug-Bilder
    debug_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug'))
    color_path = os.path.join(debug_dir, 'color.png')
    depth_path = os.path.join(debug_dir, 'depth_colormap.png')
    if os.path.exists(color_path):
        color_image = cv2.imread(color_path)
        # reconstruct a fake depth image (constant 650mm)
        depth_image = np.full((color_image.shape[0], color_image.shape[1]), 650, dtype=np.uint16)
        print('Verwende vorhandenes Debug-Color-Bild als Fallback.')
    else:
        raise SystemExit('Keine Kamera und kein Debug-Bild verfügbar. Bitte Kamera anschließen oder STORAGE/debug/color.png bereitstellen.')

# Speichere Rohdaten
cv2.imwrite(os.path.join(OUT_DIR, 'color.png'), color_image)
# Depth visualization
try:
    import matplotlib.pyplot as plt
    depth_vis = depth_image.copy()
    depth_vis = np.nan_to_num(depth_vis, nan=0.0)
    depth_norm = cv2.normalize(depth_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(OUT_DIR, 'depth_colormap.png'), depth_colormap)
    np.save(os.path.join(OUT_DIR, 'depth_raw.npy'), depth_image)
except Exception:
    # fallback simple save
    depth_norm = cv2.normalize(depth_image.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_colormap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(OUT_DIR, 'depth_colormap.png'), depth_colormap)
    np.save(os.path.join(OUT_DIR, 'depth_raw.npy'), depth_image)

# Erzeuge Height-mask über Tisch-Ebene
pipeline_det = BlockDetectionPipeline()
plane = pipeline_det.estimate_table_plane(depth_image)
if plane is None:
    print('Tisch-Ebene nicht zuverlässig gefunden, benutze Tiefenbereich-Fallback')
    min_d, max_d = pipeline_det.get_depth_range()
    depth_mask = Depth_filter(min_d, max_d, depth_image)
else:
    # Erstelle Gesamt-Height-Mask (12-200 mm)
    height_mask = pipeline_det.height_mask_from_plane(depth_image, plane, h_min=12, h_max=200, morph_kernel=(7,7), min_area=1500)
    if height_mask is None:
        print('Height-mask konnte nicht erzeugt werden, benutze Depth-range-Fallback')
        min_d, max_d = pipeline_det.get_depth_range()
        depth_mask = Depth_filter(min_d, max_d, depth_image)
    else:
        depth_mask = height_mask

# Speichere Gesamt-Maske
cv2.imwrite(os.path.join(OUT_DIR, 'height_mask.png'), (depth_mask.astype(np.uint8)))

# Führe Pipeline-Verarbeitung (Konturen, Orientierung) aus für mehrere Höhen-Slices
print('Starte Bildverarbeitung in verschiedenen Höhen-Slices...')
slices = [ (12,30), (30,80), (80,200) ]
slice_results = {}
for (hmin, hmax) in slices:
    print(f"Processing slice {hmin}-{hmax} mm...")
    if plane is not None:
        slice_mask = pipeline_det.height_mask_from_plane(depth_image, plane, h_min=hmin, h_max=hmax, morph_kernel=(7,7), min_area=500)
        if slice_mask is None or (slice_mask > 0).sum() < 50:
            print(f"  Slice {hmin}-{hmax} zu klein oder leer, verwende depth-range fallback for slice")
            slice_mask = Depth_filter(hmin, hmax, depth_image)
    else:
        slice_mask = Depth_filter(hmin, hmax, depth_image)

    # Save slice mask
    slice_name = f"slice_{hmin}_{hmax}"
    cv2.imwrite(os.path.join(OUT_DIR, f'height_mask_{slice_name}.png'), (slice_mask.astype(np.uint8)))

    # Run processing and save outputs (contours JSONs per slice)
    result_img_slice = img_processing(color_image=color_image, depth_image=depth_image, depth_mask=slice_mask)

    # copy produced contour jsons to slice-named files
    try:
        base_cont = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'save_contours.json'))
        base_block = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'block_info.json'))
        if os.path.exists(base_cont):
            import shutil
            shutil.copy(base_cont, os.path.join(OUT_DIR, f'save_contours_{slice_name}.json'))
        if os.path.exists(base_block):
            shutil.copy(base_block, os.path.join(OUT_DIR, f'block_info_{slice_name}.json'))
    except Exception as e:
        print('Fehler beim Kopieren slice results:', e)

    # Also save overlay for slice
    overlay = color_image.copy()
    try:
        with open(os.path.join(OUT_DIR, f'save_contours_{slice_name}.json'), 'r') as f:
            conts = json.load(f)
            for c in conts:
                pts = np.array(c['contour'], dtype=np.int32)
                if pts.size:
                    cv2.drawContours(overlay, [pts], -1, (0,255,0), 2)
    except Exception:
        pass

    cv2.imwrite(os.path.join(OUT_DIR, f'detection_result_{slice_name}.png'), overlay)
    slice_results[slice_name] = {
        'mask_pixels': int((slice_mask>0).sum()),
        'contours_file': os.path.join(OUT_DIR, f'save_contours_{slice_name}.json')
    }

print('Fertig. Ergebnisse gespeichert in', OUT_DIR)
print('Slice summary:', slice_results)
print('Öffne die Bilder, prüfe height_mask_*.png und detection_result_*.png')
