#!/usr/bin/env python3
"""
Kalibrierungsscript: Kamera → Roboter Koordinaten-Transformation

Vereinfachter Ablauf:
  1. ENTER → Bild wird aufgenommen
  2. Klicke auf den Block-Mittelpunkt im Bild
  3. Fahre Roboter (Panel) mit Greiferspitze genau auf den Block
  4. ENTER → Robot-Position wird gespeichert
  5. Block verschieben, wiederholen (min. 4 Punkte, über Arbeitsbereich verteilt)
  6. 'q' → Affine Transformation wird berechnet und gespeichert

Ergebnis: STORAGE/calibration_data.json mit Transformationsmatrix
          → wird automatisch von coord_calc.py geladen

Starten:  python scripts/calibrate_transform.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import json
import time
import pyrealsense2 as rs
import CODE_RED_FKT as cdf
import block_gripper as bg


# ═══════════════════════════════════════════════════════════════
#  Kamera: Bild + echte Intrinsics auslesen
# ═══════════════════════════════════════════════════════════════

def capture_frame_with_intrinsics():
    """Nimmt ein Bild auf und liest die echten Kamera-Intrinsics aus.

    Returns:
        (color_im, depth_im, intrinsics_dict) oder (None, None, None)
    """
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    profile = cdf.start_pipeline(pipeline, config)

    if profile is None:
        print("  ❌ Kamera konnte nicht gestartet werden!")
        return None, None, None

    # Echte Intrinsics aus dem Kamera-Profil lesen
    try:
        color_stream = profile.get_stream(rs.stream.color)
        intr = color_stream.as_video_stream_profile().get_intrinsics()
        intrinsics = {
            'fx': intr.fx, 'fy': intr.fy,
            'cx': intr.ppx, 'cy': intr.ppy,
            'width': intr.width, 'height': intr.height
        }
    except Exception as e:
        print(f"  ⚠️  Intrinsics nicht lesbar ({e}), nutze Defaults")
        intrinsics = {
            'fx': 610.0, 'fy': 610.0,
            'cx': 640.0, 'cy': 360.0,
            'width': 1280, 'height': 720
        }

    # Warmup: ein paar Frames verwerfen
    for _ in range(5):
        cdf.Input_Align(align, pipeline)
        time.sleep(0.1)

    # Echtes Bild aufnehmen
    depth_fr, color_fr = cdf.Input_Align(align, pipeline)
    depth_im, color_im = cdf.Convert_Inp_To_NP(depth_fr, color_fr)

    pipeline.stop()
    return color_im, depth_im, intrinsics


# ═══════════════════════════════════════════════════════════════
#  Punkt-Auswahl per Mausklick
# ═══════════════════════════════════════════════════════════════

_click_pos = None


def _mouse_cb(event, x, y, flags, param):
    """Maus-Callback: speichert Klickposition bei Linksklick."""
    global _click_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        _click_pos = (x, y)


def _get_depth_at(depth_im, px, py, radius=5):
    """Liest Tiefe als Median über kleines Fenster (robust gegen Rauschen)."""
    h, w = depth_im.shape[:2]
    y1, y2 = max(0, py - radius), min(h, py + radius)
    x1, x2 = max(0, px - radius), min(w, px + radius)
    region = depth_im[y1:y2, x1:x2]
    valid = region[region > 0]
    if len(valid) == 0:
        return 0
    return int(np.median(valid))


def click_block_center(color_im, depth_im):
    """Zeigt das Bild an — User klickt auf den Block-Mittelpunkt.

    Bedienung:
      Linksklick  = Punkt setzen (kann mehrfach korrigiert werden)
      ENTER/SPACE = bestätigen
      ESC         = abbrechen

    Returns: dict mit pixel_x, pixel_y, depth_mm  oder  None
    """
    global _click_pos
    _click_pos = None

    win = "Klicke auf Block-Mitte (ENTER=OK, ESC=Abbruch)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    cv2.setMouseCallback(win, _mouse_cb)

    print("\n  📌 Klicke auf den Block-Mittelpunkt im Bild")
    print("     Linksklick = Punkt setzen, ENTER = bestätigen, ESC = abbrechen")

    while True:
        vis = color_im.copy()

        # Anleitung oben im Bild
        cv2.putText(vis, "Klicke auf Block-Mitte, dann ENTER",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        if _click_pos:
            px, py = _click_pos
            depth_val = _get_depth_at(depth_im, px, py)

            # Fadenkreuz
            cv2.line(vis, (px - 40, py), (px + 40, py), (0, 255, 255), 1)
            cv2.line(vis, (px, py - 40), (px, py + 40), (0, 255, 255), 1)
            # Punkt
            cv2.circle(vis, (px, py), 6, (0, 0, 255), -1)
            cv2.circle(vis, (px, py), 20, (0, 0, 255), 2)
            # Info-Text
            cv2.putText(vis, f"Pixel: ({px}, {py})  Tiefe: {depth_val}mm",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF

        if key in (13, 32):  # ENTER or SPACE
            if _click_pos:
                break
        elif key == 27:  # ESC
            _click_pos = None
            break

    cv2.destroyWindow(win)

    if _click_pos is None:
        return None

    px, py = _click_pos
    depth_val = _get_depth_at(depth_im, px, py)

    print(f"  ✓ Punkt: ({px}, {py}), Tiefe: {depth_val}mm")
    return {'pixel_x': px, 'pixel_y': py, 'depth_mm': depth_val}


# ═══════════════════════════════════════════════════════════════
#  Hilfs-Funktionen
# ═══════════════════════════════════════════════════════════════

def pixel_to_cam3d(px, py, depth_mm, intrinsics):
    """Pixel + Tiefe → 3D-Punkt im Kamerakoordinatensystem."""
    fx, fy = intrinsics['fx'], intrinsics['fy']
    cx, cy = intrinsics['cx'], intrinsics['cy']
    cam_x = (px - cx) / fx * depth_mm
    cam_y = (py - cy) / fy * depth_mm
    cam_z = float(depth_mm)
    return np.array([cam_x, cam_y, cam_z])


# ═══════════════════════════════════════════════════════════════
#  Transformation berechnen (Kern der Kalibrierung)
# ═══════════════════════════════════════════════════════════════

def compute_transform(measurements, intrinsics):
    """Berechnet affine Transformation: Kamera-3D → Roboter-Offset.

    Modell für jeden Messpunkt i:
      cam_3d_i  = pixel_to_cam3d(pixel, depth, intrinsics)
      target_i  = real_robot_pos_i − capture_robot_pos_i
      target_i  = R @ cam_3d_i + t          (12 Parameter)

    Gelöst per Least-Squares:   A @ X = B
      A = [cam_x  cam_y  cam_z  1]   (N × 4)
      B = [target_x  target_y  target_z]   (N × 3)
      X = solution   (4 × 3)
      → R = X[:3, :].T   (3×3)
      → t = X[3, :]      (3,)

    Returns: R (3×3), t (3,), mean_err, max_err, per_point_errors
    """
    N = len(measurements)

    A = np.zeros((N, 4))
    B = np.zeros((N, 3))

    for i, m in enumerate(measurements):
        cam_3d = pixel_to_cam3d(m['pixel_x'], m['pixel_y'], m['depth_mm'], intrinsics)
        A[i, :3] = cam_3d
        A[i, 3] = 1.0

        cap = np.array(m['capture_pos'][:3])
        real = np.array(m['real_pos'][:3])
        B[i] = real - cap

    # Least Squares
    X, residuals, rank, sv = np.linalg.lstsq(A, B, rcond=None)

    R = X[:3, :].T   # 3×3
    t = X[3, :]       # 3

    # Fehler pro Punkt
    predicted = A @ X
    errors = np.linalg.norm(predicted - B, axis=1)
    mean_err = float(np.mean(errors))
    max_err = float(np.max(errors))

    return R, t, mean_err, max_err, errors


# ═══════════════════════════════════════════════════════════════
#  Ergebnis anzeigen + speichern
# ═══════════════════════════════════════════════════════════════

def show_results(measurements, intrinsics, R, t, mean_err, max_err, errors):
    """Druckt Auswertung und speichert Kalibrierung."""

    # ─── Tabelle ───
    print(f"\n {'#':>2} | {'Pixel':>12} | {'Tiefe':>5} | "
          f"{'Aufnahme-Pos':>24} | {'Echte Robot-Pos':>24} | {'Fehler':>6}")
    print("─" * 90)
    for i, m in enumerate(measurements):
        cp = m['capture_pos']
        rp = m['real_pos']
        print(f" {m['point_nr']:>2} | ({m['pixel_x']:>4},{m['pixel_y']:>4}) | "
              f"{m['depth_mm']:>5} | "
              f"({cp[0]:>6.1f},{cp[1]:>6.1f},{cp[2]:>6.1f}) | "
              f"({rp[0]:>6.1f},{rp[1]:>6.1f},{rp[2]:>6.1f}) | "
              f"{errors[i]:>5.1f}mm")

    # ─── Transformationsmatrix ───
    print(f"\n{'─' * 50}")
    print(f"  TRANSFORMATIONSMATRIX (Kamera → Roboter-Offset)")
    print(f"{'─' * 50}")
    print(f"\n  R (3×3 — Rotation + Achsenzuordnung):")
    for i in range(3):
        print(f"    [{R[i, 0]:>+9.4f}  {R[i, 1]:>+9.4f}  {R[i, 2]:>+9.4f}]")
    print(f"\n  t (Translation in mm):")
    print(f"    [{t[0]:>+8.2f}  {t[1]:>+8.2f}  {t[2]:>+8.2f}]")

    print(f"\n  Genauigkeit:")
    print(f"    Mittlerer Fehler: {mean_err:.1f} mm")
    print(f"    Max. Fehler:      {max_err:.1f} mm")

    # ─── Interpretation: Achsenzuordnung ───
    print(f"\n{'─' * 50}")
    print(f"  ACHSENZUORDNUNG")
    print(f"{'─' * 50}")
    cam_labels = ['Cam-X (rechts)', 'Cam-Y (unten)', 'Cam-Z (Tiefe)']
    rob_labels = ['Robot-X', 'Robot-Y', 'Robot-Z']
    for i in range(3):
        dominant_j = int(np.argmax(np.abs(R[i, :])))
        sign = "+" if R[i, dominant_j] > 0 else "−"
        scale = abs(R[i, dominant_j])
        print(f"  {rob_labels[i]:>10}  ←  {sign} {cam_labels[dominant_j]}"
              f"  (Faktor {R[i, dominant_j]:+.4f}, Skala {scale:.4f})")

    # ─── Intrinsics ───
    print(f"\n{'─' * 50}")
    print(f"  ECHTE KAMERA-INTRINSICS (aus RealSense)")
    print(f"{'─' * 50}")
    print(f"    fx = {intrinsics['fx']:.2f}  (war hardcoded: 610.0)")
    print(f"    fy = {intrinsics['fy']:.2f}  (war hardcoded: 610.0)")
    print(f"    cx = {intrinsics['cx']:.2f}  (war hardcoded: 640.0)")
    print(f"    cy = {intrinsics['cy']:.2f}  (war hardcoded: 360.0)")

    # ─── JSON speichern ───
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "STORAGE", "calibration_data.json")

    calib_data = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'intrinsics': {k: round(v, 4) if isinstance(v, float) else v
                       for k, v in intrinsics.items()},
        'transform': {
            'R': [[round(R[i, j], 6) for j in range(3)] for i in range(3)],
            't': [round(float(t[k]), 4) for k in range(3)],
            'description': 'offset = R @ cam_3d + t;  world = capture_pos + offset'
        },
        'accuracy': {
            'mean_error_mm': round(mean_err, 2),
            'max_error_mm': round(max_err, 2),
            'per_point_mm': [round(float(e), 2) for e in errors]
        },
        'measurements': measurements
    }

    with open(out_path, 'w') as f:
        json.dump(calib_data, f, indent=2)
    print(f"\n💾 Gespeichert: {out_path}")

    print(f"\n  → coord_calc.py lädt diese Datei automatisch beim nächsten Start!")


# ═══════════════════════════════════════════════════════════════
#  Hauptprogramm
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  KALIBRIERUNG: Punkt klicken → Roboter hinfahren")
    print("=" * 60)
    print()
    print("Ablauf pro Messpunkt:")
    print("  1. ENTER → Bild aufnehmen")
    print("  2. Klicke auf Block-Mittelpunkt im Bild")
    print("  3. Fahre Roboter-Greiferspitze auf genau diesen Punkt")
    print("  4. ENTER → Position speichern")
    print("  5. Block verschieben, wiederholen (min. 4×, gut verteilt)")
    print("  6. 'q' → Transformation berechnen")
    print()

    # ─── Roboter verbinden ───
    print("Verbinde mit Roboter...")
    gripper = bg.XArmBlockGripper(enable_auto_connect=True)
    if not gripper.arm:
        print("❌ Roboter nicht erreichbar!")
        return

    pos = gripper.arm.position
    print(f"✓ Roboter: X={pos[0]:.1f} Y={pos[1]:.1f} Z={pos[2]:.1f}")
    print(f"           RX={pos[3]:.1f} RY={pos[4]:.1f} RZ={pos[5]:.1f}")

    measurements = []
    intrinsics = None
    point_nr = 0

    # ─── Mess-Schleife ───
    while True:
        point_nr += 1
        print(f"\n{'─' * 50}")
        print(f"  MESSPUNKT #{point_nr}  ({len(measurements)} bisher)")
        print(f"{'─' * 50}")
        cmd = input("  ENTER = Bild aufnehmen, q = fertig: ").strip().lower()
        if cmd == 'q':
            break

        # Bild aufnehmen
        print("  📸 Nehme Bild auf...")
        color_im, depth_im, intr = capture_frame_with_intrinsics()
        if color_im is None:
            print("  ❌ Bildaufnahme fehlgeschlagen!")
            point_nr -= 1
            continue

        # Intrinsics beim ersten Mal anzeigen
        if intrinsics is None:
            intrinsics = intr
            print(f"  📐 Kamera-Intrinsics (echt):")
            print(f"     fx={intr['fx']:.1f}  fy={intr['fy']:.1f}  "
                  f"cx={intr['cx']:.1f}  cy={intr['cy']:.1f}")

        capture_pos = list(gripper.arm.position)
        print(f"  🤖 Aufnahme-Pos: X={capture_pos[0]:.1f} "
              f"Y={capture_pos[1]:.1f} Z={capture_pos[2]:.1f}")

        # User klickt auf Block-Mitte
        point = click_block_center(color_im, depth_im)
        if point is None:
            print("  ❌ Abgebrochen!")
            point_nr -= 1
            continue

        if point['depth_mm'] <= 0:
            print("  ⚠️  Tiefe = 0 am Klickpunkt! Versuch es nochmal.")
            point_nr -= 1
            continue

        # Kamera-3D anzeigen
        cam_3d = pixel_to_cam3d(point['pixel_x'], point['pixel_y'],
                                point['depth_mm'], intrinsics)
        print(f"  📍 Kamera-3D: ({cam_3d[0]:.1f}, {cam_3d[1]:.1f}, {cam_3d[2]:.1f}) mm")

        # Bild mit markiertem Punkt anzeigen (bleibt offen)
        vis = color_im.copy()
        px, py = point['pixel_x'], point['pixel_y']
        cv2.circle(vis, (px, py), 6, (0, 0, 255), -1)
        cv2.circle(vis, (px, py), 20, (0, 0, 255), 2)
        cv2.line(vis, (px - 40, py), (px + 40, py), (0, 255, 255), 1)
        cv2.line(vis, (px, py - 40), (px, py + 40), (0, 255, 255), 1)
        cv2.putText(vis, f"#{point_nr}: ({px},{py}) d={point['depth_mm']}mm",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis, "Fahre Roboter auf diesen Punkt, dann ENTER",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.imshow("Kalibrierung", vis)
        cv2.waitKey(1)

        # Warten: User fährt Roboter hin
        print(f"\n  ⏳ Fahre Roboter-Greiferspitze genau auf den markierten Punkt.")
        input("     Positioniert → ENTER...")

        # Echte Robot-Position auslesen
        real_pos = list(gripper.arm.position)
        print(f"  ✓ Robot: X={real_pos[0]:.1f} Y={real_pos[1]:.1f} "
              f"Z={real_pos[2]:.1f} RZ={real_pos[5]:.1f}")

        # Auf Bild zeichnen
        cv2.putText(vis, f"Robot: ({real_pos[0]:.0f}, {real_pos[1]:.0f}, {real_pos[2]:.0f})",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Kalibrierung", vis)
        cv2.waitKey(500)
        cv2.destroyAllWindows()

        # Speichern
        measurements.append({
            'point_nr': point_nr,
            'pixel_x': point['pixel_x'],
            'pixel_y': point['pixel_y'],
            'depth_mm': point['depth_mm'],
            'cam_3d': [round(float(v), 2) for v in cam_3d],
            'capture_pos': [round(v, 2) for v in capture_pos],
            'real_pos': [round(v, 2) for v in real_pos]
        })

        print(f"\n  ✓ Messpunkt #{point_nr} gespeichert! ({len(measurements)} total)")

    # ═══════════════════════════════════════════════════════════
    #  AUSWERTUNG
    # ═══════════════════════════════════════════════════════════

    if len(measurements) < 3:
        print(f"\n⚠️  Nur {len(measurements)} Punkte — mindestens 3 nötig für Transformation!")
        if measurements:
            _save_partial(measurements, intrinsics)
        return

    print(f"\n{'=' * 60}")
    print(f"  AUSWERTUNG — {len(measurements)} Messpunkte")
    print(f"{'=' * 60}")

    R, t, mean_err, max_err, errors = compute_transform(measurements, intrinsics)
    show_results(measurements, intrinsics, R, t, mean_err, max_err, errors)

    print(f"\n{'=' * 60}")
    print(f"  FERTIG! Kalibrierung gespeichert.")
    print(f"{'=' * 60}")


def _save_partial(measurements, intrinsics):
    """Speichert Rohdaten auch wenn zu wenig Punkte vorhanden."""
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "STORAGE", "calibration_data_partial.json")
    with open(out_path, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'intrinsics': intrinsics,
            'measurements': measurements,
            'note': 'Zu wenig Punkte fuer Transformation (min. 3)'
        }, f, indent=2)
    print(f"💾 Rohdaten gespeichert: {out_path}")


if __name__ == "__main__":
    main()
