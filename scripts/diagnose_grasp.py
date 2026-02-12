#!/usr/bin/env python3
"""
Diagnose-Script: Beobachtet einen kompletten Greifzyklus,
misst alle Zwischenwerte und analysiert den Fehler.

1. Verbindet sich mit Roboter + Kamera
2. Erkennt einen Block (gleiche Pipeline wie Hauptprogramm)
3. Berechnet Zielkoordinaten
4. Fährt den Roboter hin (OHNE zu greifen)
5. Nimmt ein zweites Kamerabild auf um zu sehen wo der Arm tatsächlich ist
6. Vergleicht Soll vs. Ist
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import pyrealsense2 as rs
import json
import time
import block_gripper as bg
from coord_calc import CoordinateConverter


def start_camera():
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    profile = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    # WICHTIG: Color-Intrinsics nehmen (weil wir zu Color alignen)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return pipe, align, profile, intr


def grab_frame(pipe, align, warmup=10):
    for _ in range(warmup):
        pipe.wait_for_frames()
    frames = align.process(pipe.wait_for_frames())
    color = np.asanyarray(frames.get_color_frame().get_data())
    depth = np.asanyarray(frames.get_depth_frame().get_data())
    return color, depth


def detect_blocks_simple(color_img, depth_img, depth_range=(200, 800)):
    """Vereinfachte Blockerkennung — gleiche Logik wie proc_pipe."""
    mask = ((depth_img >= depth_range[0]) & (depth_img <= depth_range[1])).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.dilate(mask, kernel, iterations=2)

    filtered = cv2.bitwise_and(color_img, color_img, mask=mask)

    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    edges = cv2.Canny(gray, 25, 75)

    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, morph_k)
    edges = cv2.dilate(edges, morph_k, iterations=1)
    edges = cv2.erode(edges, morph_k, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 400:
            continue
        rect = cv2.minAreaRect(cnt)
        center = rect[0]
        w, h = rect[1]
        angle = rect[2]
        if w < 10 or h < 10:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 5:
            continue

        if w < h:
            corrected_angle = angle + 90.0
            long_side, short_side = h, w
        else:
            corrected_angle = angle
            long_side, short_side = w, h

        px, py = int(center[0]), int(center[1])
        if 0 <= px < 1280 and 0 <= py < 720:
            d = int(depth_img[py, px])
            if d > 0:
                blocks.append({
                    'center': (px, py),
                    'depth': d,
                    'angle': corrected_angle,
                    'width': long_side,
                    'height': short_side,
                    'area': area,
                    'contour': cnt
                })

    blocks.sort(key=lambda b: b['area'], reverse=True)
    return blocks, edges, mask


def main():
    print("=" * 70)
    print("🔬 GREIF-DIAGNOSE — Beobachte & Analysiere")
    print("=" * 70)

    # ── 1. Roboter verbinden ──
    print("\n[1/7] Verbinde mit Roboter...")
    gripper = bg.XArmBlockGripper(enable_auto_connect=True)
    if not gripper.arm:
        print("❌ Roboter nicht erreichbar!")
        return

    start_pos = gripper.arm.position
    print(f"      Start: X={start_pos[0]:.1f}, Y={start_pos[1]:.1f}, Z={start_pos[2]:.1f}")
    print(f"      Rot:   RX={start_pos[3]:.1f}, RY={start_pos[4]:.1f}, RZ={start_pos[5]:.1f}")

    converter = CoordinateConverter()
    cobot_pos = gripper.get_current_position()

    # ── 2. Kamera starten ──
    print("\n[2/7] Starte Kamera + nehme Frame auf...")
    pipe, align, profile, intr = start_camera()
    color1, depth1 = grab_frame(pipe, align, warmup=30)
    print(f"      Frame: {color1.shape[1]}x{color1.shape[0]}")
    print(f"      Intrinsics: fx={intr.fx:.1f}, fy={intr.fy:.1f}, cx={intr.ppx:.1f}, cy={intr.ppy:.1f}")

    # ── 3. Block erkennen ──
    print("\n[3/7] Suche Blöcke...")
    table_depth = cobot_pos[2] + 456
    min_d = max(0, table_depth - 400)
    max_d = max(0, table_depth - 5)
    print(f"      Tiefenfilter: {min_d:.0f} – {max_d:.0f} mm")

    blocks, edges, mask = detect_blocks_simple(color1, depth1, (min_d, max_d))

    if not blocks:
        print("❌ Kein Block erkannt! Zeige Debug-Ansicht...")
        debug = np.hstack([color1, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)])
        cv2.namedWindow("Kein Block", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Kein Block", 1600, 450)
        cv2.imshow("Kein Block", debug)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        pipe.stop()
        return

    block = blocks[0]
    px, py = block['center']
    depth_val = block['depth']
    print(f"      ✓ Block: Pixel=({px}, {py}), Tiefe={depth_val}mm, Winkel={block['angle']:.1f}°")
    print(f"        Größe: {block['width']:.0f} x {block['height']:.0f} px, Fläche={block['area']:.0f}")

    # ── 4. Koordinaten berechnen (Schritt für Schritt) ──
    print("\n[4/7] Berechne Weltkoordinaten (Schritt für Schritt)...")
    cam_x = (px - intr.ppx) / intr.fx * depth_val
    cam_y = (py - intr.ppy) / intr.fy * depth_val
    off_x = converter.calibration.camera_offset_x
    off_y = converter.calibration.camera_offset_y
    off_z = converter.calibration.camera_offset_z

    world_x, world_y, world_z = converter.pixel_to_world(
        px, py, depth_val, cobot_pos[0], cobot_pos[1], cobot_pos[2]
    )

    print(f"      Pixel:     ({px}, {py})")
    print(f"      Tiefe:     {depth_val} mm")
    print(f"      norm_x:    ({px} - {intr.ppx:.1f}) / {intr.fx:.1f} = {(px-intr.ppx)/intr.fx:.4f}")
    print(f"      norm_y:    ({py} - {intr.ppy:.1f}) / {intr.fy:.1f} = {(py-intr.ppy)/intr.fy:.4f}")
    print(f"      cam_x:     {cam_x:.1f}")
    print(f"      cam_y:     {cam_y:.1f}")
    print(f"      offset_x:  {off_x}")
    print(f"      offset_y:  {off_y}")
    print(f"      offset_z:  {off_z}")
    print(f"      cobot_pos: ({cobot_pos[0]:.1f}, {cobot_pos[1]:.1f}, {cobot_pos[2]:.1f})")
    print(f"      ────────────────────────")
    print(f"      world_x = {cam_x:.1f} + {off_x} + {cobot_pos[0]:.1f} = {world_x:.1f}")
    print(f"      world_y = {cam_y:.1f} + {off_y} + {cobot_pos[1]:.1f} = {world_y:.1f}")
    print(f"      world_z = {off_z} - {depth_val} + {cobot_pos[2]:.1f} = {world_z:.1f}")

    # Greifer-Winkel
    grasp_rz = block['angle'] + 90.0
    while grasp_rz > 90:
        grasp_rz -= 180
    while grasp_rz < -90:
        grasp_rz += 180
    print(f"\n      Greifer-RZ: {block['angle']:.1f}° + 90° → normiert: {grasp_rz:.1f}°")

    # ── 5. Diagnose-Bild zeigen ──
    print("\n[5/7] Zeige Diagnose-Bild...")
    vis = color1.copy()
    cv2.drawContours(vis, [block['contour']], -1, (0, 255, 0), 2)
    cv2.circle(vis, (px, py), 10, (0, 0, 255), -1)

    # Winkel-Linie
    ang_rad = np.radians(block['angle'])
    dx, dy = int(60 * np.cos(ang_rad)), int(60 * np.sin(ang_rad))
    cv2.line(vis, (px - dx, py - dy), (px + dx, py + dy), (255, 0, 0), 2)

    info = [
        f"=== DIAGNOSE ===",
        f"Pixel: ({px}, {py})  Tiefe: {depth_val}mm",
        f"Cam3D: ({cam_x:.1f}, {cam_y:.1f})",
        f"Offsets: ({off_x}, {off_y}, {off_z})",
        f"Cobot: ({cobot_pos[0]:.1f}, {cobot_pos[1]:.1f}, {cobot_pos[2]:.1f})",
        f"",
        f"Welt-Ziel: ({world_x:.1f}, {world_y:.1f}, {world_z:.1f})",
        f"Greifer-RZ: {grasp_rz:.1f} deg",
        f"",
        f"SPACE = Roboter faehrt hin",
        f"  q   = Abbrechen",
    ]
    for i, line in enumerate(info):
        c = (0, 255, 0) if "===" in line else (0, 255, 255)
        if "Welt" in line:
            c = (0, 165, 255)
        cv2.putText(vis, line, (10, 28 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(vis, line, (10, 28 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)

    cv2.namedWindow("Diagnose", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Diagnose", 1600, 900)
    cv2.imshow("Diagnose", vis)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        print("      Abgebrochen.")
        cv2.destroyAllWindows()
        pipe.stop()
        return
    cv2.destroyAllWindows()

    # ── 6. Roboter fährt ÜBER den Block ──
    print("\n[6/7] Fahre Roboter 50mm ÜBER den Block (ohne Greifen)...")
    gripper.open_gripper()

    target_z = max(world_z + 50, 80)
    print(f"      Ziel: ({world_x:.1f}, {world_y:.1f}, {target_z:.1f}), RZ={grasp_rz:.1f}°")

    gripper._ensure_ready()
    ok = gripper.move_to_position(world_x, world_y, target_z, rx=180.0, ry=0.0, rz=grasp_rz)
    if not ok:
        print("❌ Bewegung fehlgeschlagen!")
        pipe.stop()
        return

    time.sleep(1.5)

    after = gripper.arm.position
    print(f"      Ist-Position:  X={after[0]:.1f}, Y={after[1]:.1f}, Z={after[2]:.1f}")
    print(f"      Soll-Position: X={world_x:.1f}, Y={world_y:.1f}, Z={target_z:.1f}")
    move_err_x = after[0] - world_x
    move_err_y = after[1] - world_y
    move_err_z = after[2] - target_z
    print(f"      Move-Fehler:   dX={move_err_x:.1f}, dY={move_err_y:.1f}, dZ={move_err_z:.1f}")

    # ── 7. Zweites Bild aufnehmen ──
    print("\n[7/7] Zweites Kamerabild (Arm über Block)...")
    color2, depth2 = grab_frame(pipe, align, warmup=10)
    pipe.stop()

    # Vergleichsbild
    h_img = color1.shape[0]
    sep = np.full((h_img, 4, 3), (0, 255, 0), dtype=np.uint8)
    compare = np.hstack([color1, sep, color2])

    cv2.putText(compare, "VORHER (Block erkannt)", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(compare, "NACHHER (Arm ueber Block?)", (1320, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)

    # Markiere Block-Position im VORHER-Bild
    cv2.circle(compare, (px, py), 15, (0, 0, 255), 3)
    cv2.putText(compare, f"Block ({px},{py})", (px + 20, py), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    err_2d = np.sqrt(move_err_x**2 + move_err_y**2)

    result = [
        f"Soll:  ({world_x:.1f}, {world_y:.1f}, {target_z:.1f})",
        f"Ist:   ({after[0]:.1f}, {after[1]:.1f}, {after[2]:.1f})",
        f"dX={move_err_x:.1f}  dY={move_err_y:.1f}  dZ={move_err_z:.1f}",
        f"2D-Fehler: {err_2d:.1f} mm",
        f"",
        f"Steht Greifer UEBER dem Block?",
        f"Falls versetzt: Offsets korrigieren.",
    ]
    for i, line in enumerate(result):
        cv2.putText(compare, line, (1320, 90 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 4)
        cv2.putText(compare, line, (1320, 90 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.namedWindow("Vergleich", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Vergleich", 1600, 450)
    cv2.imshow("Vergleich", compare)

    # ── Ergebnis ──
    print("\n" + "=" * 70)
    print("📊 ANALYSE")
    print("=" * 70)
    print(f"  Block-Pixel:   ({px}, {py}), Tiefe={depth_val}mm")
    print(f"  Cam-3D:        cam_x={cam_x:.1f}, cam_y={cam_y:.1f}")
    print(f"  Welt (Soll):   ({world_x:.1f}, {world_y:.1f}, {world_z:.1f})")
    print(f"  Robot (Ist):   ({after[0]:.1f}, {after[1]:.1f}, {after[2]:.1f})")
    print(f"  Move-Fehler:   dX={move_err_x:.1f}, dY={move_err_y:.1f}, dZ={move_err_z:.1f}")
    print(f"  2D-Fehler:     {err_2d:.1f} mm")

    if err_2d < 5:
        print("\n  ✅ SEHR GUT (<5mm)")
    elif err_2d < 15:
        print("\n  ⚠️  OK (5-15mm) — Feintuning nötig")
    elif err_2d < 50:
        print("\n  ❌ Deutlicher Fehler (15-50mm)")
    else:
        print("\n  🔴 Stark daneben (>50mm) — Achsen/Offsets prüfen")

    print("\n  Schaue im Bildfenster ob der Greifer über dem Block steht!")
    print("  Drücke beliebige Taste zum Beenden...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Zurück
    print("\n  Fahre zurück zur Startposition...")
    gripper.move_to_position(start_pos[0], start_pos[1], start_pos[2],
                              rx=start_pos[3], ry=start_pos[4], rz=start_pos[5])
    print("  ✓ Fertig!")


if __name__ == "__main__":
    main()
