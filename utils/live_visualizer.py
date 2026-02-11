#!/usr/bin/env python3
"""
Live-Visualizer for interactive tuning.
Shows: raw gray, CLAHE, Canny, depth mask, height map, overlap
Trackbars: Canny lower/upper, min_depth, max_depth, overlap_thresh
Keys: 's' save debug images, 'q' quit
"""
import sys
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os
import time
import cv2
import numpy as np
import CODE_RED_FKT as cdf
from block_gripper import BlockDetectionPipeline

OUT_DIR = os.path.join(str(ROOT), 'STORAGE', 'debug')
os.makedirs(OUT_DIR, exist_ok=True)

WINDOW = 'Live Visualizer'
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

# Trackbars
def nothing(x):
    pass

cv2.createTrackbar('Canny Low', WINDOW, 30, 255, nothing)
cv2.createTrackbar('Canny High', WINDOW, 120, 500, nothing)
cv2.createTrackbar('Min Depth', WINDOW, 100, 2000, nothing)
cv2.createTrackbar('Max Depth', WINDOW, 800, 4000, nothing)
cv2.createTrackbar('OverlapPx', WINDOW, 50, 2000, nothing)


def capture_frame(pipeline, align):
    depth_fr, color_fr = cdf.Input_Align(align, pipeline)
    if depth_fr is None or color_fr is None:
        return None, None
    depth_im, color_im = cdf.Convert_Inp_To_NP(depth_fr, color_fr)
    return depth_im, color_im


def draw_combined(color_im, gray, clahe_bgr, edges, depth_mask_u8, hm_vis, overlap_vis):
    # Resize small previews and stack
    h, w = color_im.shape[:2]
    small = lambda img: cv2.resize(img, (w//3, h//3))
    top = np.hstack((small(color_im), small(clahe_bgr), small(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))))
    bottom = np.hstack((small(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)), small(depth_mask_u8), small(hm_vis)))
    center = np.hstack((bottom, small(overlap_vis))) if bottom.shape[1] + small(overlap_vis).shape[1] <= top.shape[1]*2 else np.hstack((bottom, small(overlap_vis)))
    vis = np.vstack((top, bottom))
    return vis


def main():
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    profile = cdf.start_pipeline(pipeline, config)
    detector = BlockDetectionPipeline()

    try:
        while True:
            depth_im, color_im = capture_frame(pipeline, align)
            if depth_im is None or color_im is None:
                time.sleep(0.1)
                continue

            # Read trackbars
            low = cv2.getTrackbarPos('Canny Low', WINDOW)
            high = cv2.getTrackbarPos('Canny High', WINDOW)
            min_d = cv2.getTrackbarPos('Min Depth', WINDOW)
            max_d = cv2.getTrackbarPos('Max Depth', WINDOW)
            overlap_px = cv2.getTrackbarPos('OverlapPx', WINDOW)

            # Prepare images
            gray_raw = cv2.cvtColor(color_im, cv2.COLOR_BGR2GRAY)
            clahe_bgr = cdf.CLAHE_Filter(color_im)
            gray_clahe = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)

            # Canny on CLAHE
            edges = cv2.Canny(gray_clahe, max(1, low), max(2, high))

            # Depth mask
            depth_mask_bool = cdf.Depth_filter(min_d, max_d, depth_im)
            depth_mask_u8 = (depth_mask_bool.astype(np.uint8) * 255)

            # Height map and plane-based mask (best-effort)
            try:
                plane = detector.estimate_table_plane(depth_im)
                hm = detector.height_map_from_plane(depth_im, plane)
                mask_from_plane = detector.height_mask_from_plane(depth_im, plane, h_min=8, h_max=200)
                if mask_from_plane is None:
                    mask_plane_u8 = np.zeros_like(depth_mask_u8)
                else:
                    mask_plane_u8 = (mask_from_plane.astype(np.uint8) * 255)
                # normalize hm for display
                hm_vis = np.nan_to_num(hm, nan=0.0)
                hm_vis = cv2.normalize(hm_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                hm_vis = cv2.applyColorMap(hm_vis, cv2.COLORMAP_JET)
            except Exception:
                mask_plane_u8 = np.zeros_like(depth_mask_u8)
                hm_vis = np.zeros((color_im.shape[0], color_im.shape[1], 3), dtype=np.uint8)

            # Contours from edges
            _, thr = cv2.threshold(edges, 10, 255, cv2.THRESH_BINARY)
            cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # draw contours
            cont_img = color_im.copy()
            cv2.drawContours(cont_img, cnts, -1, (0,255,0), 2)

            # Compute overlap between contour masks and depth mask
            overlap_vis = np.zeros_like(color_im)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 200:  # skip tiny ones
                    continue
                contour_mask = np.zeros(depth_mask_u8.shape, dtype=np.uint8)
                cv2.drawContours(contour_mask, [c], -1, 255, -1)
                overlap = cv2.bitwise_and(contour_mask, depth_mask_u8)
                if cv2.countNonZero(overlap) > overlap_px:
                    # highlight overlapping contour in red
                    cv2.drawContours(overlap_vis, [c], -1, (0,0,255), -1)

            # Compose display
            disp = np.hstack((
                cv2.resize(color_im, (640,360)),
                cv2.resize(cv2.cvtColor(gray_raw, cv2.COLOR_GRAY2BGR), (640,360)),
                cv2.resize(cv2.cvtColor(gray_clahe, cv2.COLOR_GRAY2BGR), (640,360))
            ))

            disp2 = np.hstack((
                cv2.resize(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), (640,360)),
                cv2.resize(cv2.cvtColor(depth_mask_u8, cv2.COLOR_GRAY2BGR), (640,360)),
                cv2.resize(hm_vis, (640,360))
            ))

            combined = np.vstack((disp, disp2))
            # overlay overlap_vis as semi-transparent
            ov_small = cv2.resize(overlap_vis, (combined.shape[1], combined.shape[0]))
            alpha = 0.6
            combined = cv2.addWeighted(combined, 1.0, ov_small, alpha, 0)

            cv2.imshow(WINDOW, combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                ts = int(time.time())
                cv2.imwrite(os.path.join(OUT_DIR, f'color_{ts}.png'), color_im)
                cv2.imwrite(os.path.join(OUT_DIR, f'gray_{ts}.png'), gray_raw)
                cv2.imwrite(os.path.join(OUT_DIR, f'clahe_{ts}.png'), clahe_bgr)
                cv2.imwrite(os.path.join(OUT_DIR, f'edges_{ts}.png'), edges)
                cv2.imwrite(os.path.join(OUT_DIR, f'depthmask_{ts}.png'), depth_mask_u8)
                cv2.imwrite(os.path.join(OUT_DIR, f'plane_mask_{ts}.png'), mask_plane_u8)
                cv2.imwrite(os.path.join(OUT_DIR, f'heightmap_{ts}.png'), hm_vis)
                print('Saved debug images to', OUT_DIR)

    finally:
        cdf.stop_pipeline(pipeline)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
