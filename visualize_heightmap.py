#!/usr/bin/env python3
"""
Visualize height map and object mask using BlockDetectionPipeline.
Run this to capture a few depth frames, estimate the table plane, and show results.
"""
import time
import numpy as np
import cv2
import CODE_RED_FKT as cdf
from block_gripper import BlockDetectionPipeline


def capture_median_depth(frames=7):
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    profile = cdf.start_pipeline(pipeline, config)
    depth_stack = []
    try:
        for i in range(frames):
            depth_fr, color_fr = cdf.Input_Align(align, pipeline)
            if depth_fr is None:
                time.sleep(0.1)
                continue
            d, c = cdf.Convert_Inp_To_NP(depth_fr, color_fr)
            if d is None:
                continue
            depth_stack.append(d)
            time.sleep(0.1)
    finally:
        cdf.stop_pipeline(pipeline)

    if len(depth_stack) == 0:
        return None
    return np.median(np.stack(depth_stack, axis=0), axis=0).astype(np.uint16)


if __name__ == '__main__':
    print('Starte Aufnahme (5 frames) und Schätzung...')
    depth_med = capture_median_depth(frames=5)
    if depth_med is None:
        print('Keine Depth-Frames erhalten')
        exit(1)

    pipeline = BlockDetectionPipeline()
    plane = pipeline.estimate_table_plane(depth_med)
    if plane is None:
        print('Keine Tisch-Ebene gefunden (Plane ist None)')
        exit(2)

    hm = pipeline.height_map_from_plane(depth_med, plane)
    mask = pipeline.height_mask_from_plane(depth_med, plane, h_min=8, h_max=250)

    # Visualize
    hm_vis = np.nan_to_num(hm, nan=0.0)
    hm_norm = cv2.normalize(hm_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hm_col = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)

    depth_col = cv2.convertScaleAbs(depth_med, alpha=0.03)
    depth_colormap = cv2.applyColorMap(depth_col, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(depth_colormap, 0.6, hm_col, 0.4, 0)

    cv2.imshow('Depth (colormap)', depth_colormap)
    cv2.imshow('Height map (colormap)', hm_col)
    cv2.imshow('Overlay', overlay)
    cv2.imshow('Object mask', mask)

    print('Press any key in window to exit')
    cv2.waitKey(0)
    cv2.destroyAllWindows()
