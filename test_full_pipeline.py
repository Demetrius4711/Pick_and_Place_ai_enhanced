#!/usr/bin/env python3
"""
Test für die vollständige Pipeline: Konturen → Zentroide → Orientierung
"""
import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import cv2
import numpy as np
import json

# Pfade
path_contours = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/save_contours.json"
path_blockdata = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/block_info.json"

print("=" * 60)
print("TEST: Vollständige Pipeline")
print("=" * 60)

# Erstelle Test-Daten basierend auf echten Konturen
print("\n1. Lade Konturen aus gespeicherten Daten...")
try:
    contours = cdf.load_contours_from_json(path_contours)
    print(f"   ✓ {len(contours)} Konturen geladen")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    exit(1)

# Berechne Zentroide
print("\n2. Berechne Zentroide...")
try:
    centroids = cdf.calculate_centroids(contours)
    print(f"   ✓ {len(centroids)} Zentroide berechnet")
    for i, c in enumerate(centroids[:2]):
        print(f"      Block {i}: center=({c['cx']}, {c['cy']}), area={c['area']:.0f}")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Speichere Zentroide
print("\n3. Speichere Zentroide...")
try:
    cdf.save_centroids_to_json(centroids, path_blockdata)
    print(f"   ✓ Zentroide gespeichert")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    exit(1)

# Berechne Orientierung
print("\n4. Berechne Orientierungsvektoren...")
try:
    orientation_data = cdo.calculate_block_orientation_vektor(contours, path_blockdata)
    print(f"   ✓ {len(orientation_data)} Orientierungen berechnet")
    for i, o in enumerate(orientation_data[:2]):
        print(f"      Block {i}: angle={o['angle']:.2f}°, center={o['center']}, id={o['id']}")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Speichere Orientierungsdaten
print("\n5. Speichere Orientierungsdaten...")
try:
    cdo.update_json_with_blockdata(path_blockdata, orientation_data)
    print(f"   ✓ Orientierungsdaten gespeichert")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Lade und verifiziere die gespeicherten Daten
print("\n6. Verifiziere gespeicherte Daten...")
try:
    with open(path_blockdata, "r") as f:
        saved_data = json.load(f)
    print(f"   ✓ {len(saved_data)} Blöcke in block_info.json")
    for i, block in enumerate(saved_data[:2]):
        print(f"      Block {i}: id={block['id']}, center={block['center']}, angle={block['angle']:.2f}°")
        if 'main_axis_x' in block:
            print(f"               main_axis_x={block['main_axis_x']:.4f}, main_axis_y={block['main_axis_y']:.4f}")
except Exception as e:
    print(f"   ✗ Fehler: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "=" * 60)
print("✓ ALLE TESTS BESTANDEN!")
print("=" * 60)
