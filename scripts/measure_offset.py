#!/usr/bin/env python3
"""
Offset-Messung: Vergleicht berechnete Weltkoordinaten mit der echten Roboterposition.

Anleitung:
1. Fahre den Roboter-TCP (Greiferspitze) auf einen gut sichtbaren Punkt
2. Starte dieses Script
3. Klicke im Kamerabild auf die Stelle wo die Greiferspitze ist
4. Das Script zeigt dir den Fehler und die nötigen Offsets
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import pyrealsense2 as rs
import block_gripper as bg

clicked_point = None

def mouse_callback(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)
        print(f"  Klick: Pixel ({x}, {y})")

def main():
    global clicked_point

    print("=" * 60)
    print("🔧 OFFSET-MESSUNG")
    print("=" * 60)

    # 1. Roboter verbinden
    print("\n[1] Verbinde mit Roboter...")
    gripper = bg.XArmBlockGripper(enable_auto_connect=True)
    if not gripper.arm:
        print("❌ Roboter nicht erreichbar!")
        return

    rp = gripper.arm.position  # [x, y, z, rx, ry, rz]
    print(f"    Robot-TCP: X={rp[0]:.1f}, Y={rp[1]:.1f}, Z={rp[2]:.1f}")
    print(f"    Rotation:  RX={rp[3]:.1f}, RY={rp[4]:.1f}, RZ={rp[5]:.1f}")

    # 2. Kamera
    print("\n[2] Starte Kamera...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    profile = pipe.start(cfg)
    align = rs.align(rs.stream.color)

    # WICHTIG: Color-Intrinsics nehmen (weil aligned zu Color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"    Intrinsics: fx={intr.fx:.1f}, fy={intr.fy:.1f}, cx={intr.ppx:.1f}, cy={intr.ppy:.1f}")

    # 3. Frame aufnehmen (30 Warmup)
    print("\n[3] Nehme Frame auf...")
    for _ in range(30):
        pipe.wait_for_frames()
    frames = align.process(pipe.wait_for_frames())
    pipe.stop()

    color_img = np.asanyarray(frames.get_color_frame().get_data())
    depth_img = np.asanyarray(frames.get_depth_frame().get_data())
    print(f"    Frame OK: {color_img.shape[1]}x{color_img.shape[0]}")

    # 4. Klick-UI — GROßES FENSTER
    print("\n[4] Klicke auf die GREIFERSPITZE im Bild!")
    print("    'r' = Reset, 'q' = Beenden")

    win_name = "Offset-Messung (Klicke auf Greiferspitze)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1600, 900)
    cv2.setMouseCallback(win_name, mouse_callback)

    base = color_img.copy()
    # Fadenkreuz Bildmitte
    h, w = base.shape[:2]
    cv2.line(base, (w//2-30, h//2), (w//2+30, h//2), (0, 0, 255), 1)
    cv2.line(base, (w//2, h//2-30), (w//2, h//2+30), (0, 0, 255), 1)

    while True:
        show = base.copy()

        if clicked_point:
            px, py = clicked_point
            d = int(depth_img[py, px])

            # Kamera-3D
            cam_x = (px - intr.ppx) / intr.fx * d
            cam_y = (py - intr.ppy) / intr.fy * d

            cv2.circle(show, (px, py), 10, (0, 255, 0), 2)
            cv2.circle(show, (px, py), 3, (0, 255, 0), -1)

            lines = [
                f"Pixel: ({px}, {py})   Tiefe: {d} mm",
                f"Cam3D: x={cam_x:.1f}  y={cam_y:.1f}  z={d}",
                f"Robot: X={rp[0]:.1f}  Y={rp[1]:.1f}  Z={rp[2]:.1f}",
                f"",
                f"--- Achsen-Zuordnungen (noetige Offsets) ---",
                f"A) norm:   off_x={-cam_x:.0f}  off_y={-cam_y:.0f}",
                f"B) swap:   off_x={-cam_y:.0f}  off_y={-cam_x:.0f}",
                f"C) mirror: off_x={cam_x:.0f}   off_y={cam_y:.0f}",
                f"D) sw+mir: off_x={cam_y:.0f}   off_y={cam_x:.0f}",
                f"",
                f"off_z = {d:.0f}  (damit Z stimmt)",
            ]

            for i, line in enumerate(lines):
                cv2.putText(show, line, (10, 30 + i * 28),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(show, line, (10, 30 + i * 28),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow(win_name, show)
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            clicked_point = None

    cv2.destroyAllWindows()

    # 5. Ergebnis im Terminal
    if clicked_point:
        px, py = clicked_point
        d = int(depth_img[py, px])
        cam_x = (px - intr.ppx) / intr.fx * d
        cam_y = (py - intr.ppy) / intr.fy * d

        print(f"\n{'='*60}")
        print(f"📊 ERGEBNIS")
        print(f"{'='*60}")
        print(f"Pixel:  ({px}, {py})   Tiefe: {d} mm")
        print(f"Cam3D:  cam_x={cam_x:.1f}, cam_y={cam_y:.1f}, cam_z={d}")
        print(f"Robot:  X={rp[0]:.1f}, Y={rp[1]:.1f}, Z={rp[2]:.1f}")
        print()
        print("Achsenzuordnungen:")
        print(f"  A) robot_x = cam_x + {-cam_x:.1f},  robot_y = cam_y + {-cam_y:.1f}")
        print(f"  B) robot_x = cam_y + {-cam_y:.1f},  robot_y = cam_x + {-cam_x:.1f}")
        print(f"  C) robot_x = -cam_x + {cam_x:.1f},  robot_y = -cam_y + {cam_y:.1f}")
        print(f"  D) robot_x = -cam_y + {cam_y:.1f},  robot_y = -cam_x + {cam_x:.1f}")
        print()
        print(f"  off_z = {d}  (world_z = off_z - depth + cobot_z)")
        print()
        print("Teile mir die Werte mit und welche Variante (A/B/C/D) passt!")

if __name__ == "__main__":
    main()
