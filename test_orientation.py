#!/usr/bin/env python3
import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import json
import numpy as np

# Test Daten
path_moments = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/block_info.json"
path_contours = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/save_contours.json"

print("=" * 50)
print("TEST: load_centroids_from_json")
print("=" * 50)

try:
    moments_data = cdf.load_centroids_from_json(path_moments)
    print(f"Type: {type(moments_data)}")
    print(f"Shape: {moments_data.shape if hasattr(moments_data, 'shape') else len(moments_data)}")
    print(f"First element: {moments_data[0]}")
    print(f"Data:\n{moments_data}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 50)
print("TEST: load_contours_from_json")
print("=" * 50)

try:
    contours_data = cdf.load_contours_from_json(path_contours)
    print(f"Type: {type(contours_data)}")
    print(f"Length: {len(contours_data)}")
    print(f"First contour type: {type(contours_data[0])}")
    print(f"First contour shape: {np.array(contours_data[0]).shape}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 50)
print("TEST: calculate_block_orientation_vektor")
print("=" * 50)

try:
    contours = cdf.load_contours_from_json(path_contours)
    result = cdo.calculate_block_orientation_vektor(contours, path_moments)
    print(f"Result: {result}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
