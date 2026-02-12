"""
Koordinaten-Umwandlung: Bildkoordinaten (Pixel) → Weltkoordinaten (mm)

Die Kamera hat einen Offset von 70 mm in negative Richtung (Z-Richtung).
"""

import numpy as np
import cv2
import json
import os


class CameraCalibration:
    """
    Kalibrierungsparameter für die Kamera.
    Diese müssen basierend auf der echten Kamera kalibriert werden.
    """
    def __init__(self):
        # Brennweite in Pixeln (focal length) - Standard für RealSense D435
        self.fx = 610.0  # Brennweite X (in Pixeln)
        self.fy = 610.0  # Brennweite Y (in Pixeln)
        
        # Hauptpunkt (Principal Point) - Bildmitte
        self.cx = 640.0  # X-Koordinate des Hauptpunkts (Bildmitte)
        self.cy = 360.0  # Y-Koordinate des Hauptpunkts (Bildmitte)
        
        # Bildauflösung
        self.image_width = 1280
        self.image_height = 720
        
        # Kamera-Offset (kalibriert per Offset-Messung 2026-02-12)
        # Gemessen bei Robot-TCP (235.8, 243.3, 299.1), Tiefe 456mm
        # Formel: world = cam_3d + offset + cobot_pos
        self.camera_offset_x = -151.0  # mm (gemessen: cam_x=150.9 → robot_x=235.8)
        self.camera_offset_y = -239.0  # mm (gemessen: cam_y=238.6 → robot_y=243.3)
        self.camera_offset_z = 456.0   # mm (gemessen: depth=456 → robot_z=299.1)
        
        # Rotationsmatrix der Kamera relativ zur Cobot-Base (optional)
        # Annahme: Kamera schaut senkrecht nach unten (Z-Achse)
        self.rotation_matrix = np.eye(3)
    
    def update_focal_length(self, fx, fy):
        """Aktualisiere Brennweite nach Kalibrierung."""
        self.fx = fx
        self.fy = fy
    
    def update_principal_point(self, cx, cy):
        """Aktualisiere Hauptpunkt nach Kalibrierung."""
        self.cx = cx
        self.cy = cy
    
    def update_camera_offset(self, offset_x, offset_y, offset_z):
        """Aktualisiere Kamera-Offset."""
        self.camera_offset_x = offset_x
        self.camera_offset_y = offset_y
        self.camera_offset_z = offset_z


class CoordinateConverter:
    """
    Konvertierung zwischen Bildkoordinaten und Weltkoordinaten.
    """
    
    def __init__(self, calibration=None, auto_load=True):
        """
        :param calibration: CameraCalibration Objekt (oder None für Standard)
        :param auto_load: Automatisch Kalibrierung aus STORAGE/ laden falls vorhanden
        """
        self.calibration = calibration if calibration else CameraCalibration()
        self._transform_R = None   # 3×3 Rotations-/Skalierungsmatrix
        self._transform_t = None   # 3-Vektor Translation
        self._calibrated = False

        if auto_load:
            default_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "STORAGE", "calibration_data.json"
            )
            if os.path.exists(default_path):
                self.load_calibration(default_path)

    def load_calibration(self, filepath):
        """Lade Kalibrierungsdaten (R, t, Intrinsics) aus JSON.

        Die Datei wird von scripts/calibrate_transform.py erzeugt.
        Format: { transform: { R: [[...]], t: [...] }, intrinsics: { fx, fy, cx, cy } }
        """
        try:
            with open(filepath) as f:
                data = json.load(f)
        except Exception as e:
            print(f"⚠️  Kalibrierung nicht ladbar: {e}")
            return False

        if 'transform' not in data:
            # Nur Intrinsics vorhanden — trotzdem laden (echte Kamerawerte)
            if 'intrinsics' in data:
                intr = data['intrinsics']
                self.calibration.fx = intr.get('fx', self.calibration.fx)
                self.calibration.fy = intr.get('fy', self.calibration.fy)
                self.calibration.cx = intr.get('cx', self.calibration.cx)
                self.calibration.cy = intr.get('cy', self.calibration.cy)
                print(f"✓ Kamera-Intrinsics geladen (fx={self.calibration.fx:.1f}, "
                      f"fy={self.calibration.fy:.1f}, cx={self.calibration.cx:.1f}, "
                      f"cy={self.calibration.cy:.1f})")
                print("  ⚠️  Keine Transformation — nutze manuelle Offsets")
            return False

        self._transform_R = np.array(data['transform']['R'])  # 3×3
        self._transform_t = np.array(data['transform']['t'])   # 3

        # Intrinsics aktualisieren (echte Werte von der Kamera)
        if 'intrinsics' in data:
            intr = data['intrinsics']
            self.calibration.fx = intr.get('fx', self.calibration.fx)
            self.calibration.fy = intr.get('fy', self.calibration.fy)
            self.calibration.cx = intr.get('cx', self.calibration.cx)
            self.calibration.cy = intr.get('cy', self.calibration.cy)

        self._calibrated = True
        acc = data.get('accuracy', {})
        ts = data.get('timestamp', '?')
        print(f"✓ Kalibrierung geladen ({ts}, "
              f"Fehler: ∅{acc.get('mean_error_mm', '?')}mm, "
              f"max {acc.get('max_error_mm', '?')}mm)")
        return True

    @property
    def is_calibrated(self):
        return self._calibrated

    def pixel_to_world(self, pixel_x, pixel_y, depth_mm, cobot_x=0, cobot_y=0, cobot_z=0):
        """
        Konvertiere Bildkoordinaten (Pixel) zu Weltkoordinaten.
        
        :param pixel_x: X-Koordinate im Bild (Pixel)
        :param pixel_y: Y-Koordinate im Bild (Pixel)
        :param depth_mm: Tiefe vom Tiefensensor (mm)
        :param cobot_x: Aktuelle X-Position des Cobots (mm)
        :param cobot_y: Aktuelle Y-Position des Cobots (mm)
        :param cobot_z: Aktuelle Z-Position des Cobots (mm)
        
        :return: (world_x, world_y, world_z) - Weltkoordinaten in mm
        """
        # ── Kalibrierte Transformation (wenn vorhanden) ──
        if self._calibrated:
            norm_x = (pixel_x - self.calibration.cx) / self.calibration.fx
            norm_y = (pixel_y - self.calibration.cy) / self.calibration.fy
            cam_3d = np.array([norm_x * depth_mm, norm_y * depth_mm, float(depth_mm)])
            offset = self._transform_R @ cam_3d + self._transform_t
            return (offset[0] + cobot_x, offset[1] + cobot_y, offset[2] + cobot_z)

        # ── Fallback: manuelle Offsets (ohne Kalibrierung) ──
        # Schritt 1: Normalisierte Bildkoordinaten berechnen
        norm_x = (pixel_x - self.calibration.cx) / self.calibration.fx
        norm_y = (pixel_y - self.calibration.cy) / self.calibration.fy
        
        # Schritt 2: 3D-Punkt in Kamera-Koordinaten berechnen
        cam_x = norm_x * depth_mm
        cam_y = norm_y * depth_mm
        cam_z = depth_mm
        
        # Schritt 3+4: Kamera-Offset anwenden
        world_x = cam_x + self.calibration.camera_offset_x
        world_y = cam_y + self.calibration.camera_offset_y
        world_z = self.calibration.camera_offset_z - cam_z
        
        # Schritt 5: Cobot-Position addieren
        final_x = world_x + cobot_x
        final_y = world_y + cobot_y
        final_z = world_z + cobot_z
        
        return (final_x, final_y, final_z)
    
    def world_to_pixel(self, world_x, world_y, world_z, cobot_x=0, cobot_y=0, cobot_z=0):
        """
        Konvertiere Weltkoordinaten zu Bildkoordinaten (umgekehrte Richtung).
        
        :param world_x: Weltkoordinate X (mm)
        :param world_y: Weltkoordinate Y (mm)
        :param world_z: Weltkoordinate Z (mm)
        :param cobot_x: Aktuelle X-Position des Cobots (mm)
        :param cobot_y: Aktuelle Y-Position des Cobots (mm)
        :param cobot_z: Aktuelle Z-Position des Cobots (mm)
        
        :return: (pixel_x, pixel_y, depth) - Bildkoordinaten
        """
        # Kehre die Cobot-Position um
        cam_x = world_x - cobot_x
        cam_y = world_y - cobot_y
        cam_z = world_z - cobot_z
        
        # Kamera-Offset zurückrechnen (X/Y)
        cam_x -= self.calibration.camera_offset_x
        cam_y -= self.calibration.camera_offset_y
        
        # Z invertieren: depth = camera_offset_z - cam_z
        # (Umkehrung von: world_z = camera_offset_z - depth)
        depth_mm = self.calibration.camera_offset_z - cam_z
        
        if depth_mm <= 0:
            return None, None, None  # Punkt ist hinter der Kamera
        
        # Pixel-Koordinaten berechnen
        pixel_x = (cam_x * self.calibration.fx / depth_mm) + self.calibration.cx
        pixel_y = (cam_y * self.calibration.fy / depth_mm) + self.calibration.cy
        
        # Prüfe ob Pixel innerhalb des Bildes
        if (pixel_x < 0 or pixel_x >= self.calibration.image_width or 
            pixel_y < 0 or pixel_y >= self.calibration.image_height):
            return None, None, None  # Punkt außerhalb des Bildes
        
        return (pixel_x, pixel_y, depth_mm)
    
    def batch_pixel_to_world(self, pixel_coords, depth_values, cobot_pos=(0, 0, 0)):
        """
        Konvertiere mehrere Bildkoordinaten auf einmal.
        
        :param pixel_coords: Liste von (pixel_x, pixel_y) Tupeln
        :param depth_values: Liste von Tiefenwerten (mm)
        :param cobot_pos: Tuple (cobot_x, cobot_y, cobot_z)
        
        :return: Liste von (world_x, world_y, world_z) Tupeln
        """
        world_coords = []
        for (px, py), depth in zip(pixel_coords, depth_values):
            world = self.pixel_to_world(px, py, depth, *cobot_pos)
            world_coords.append(world)
        return world_coords


def demo():
    """
    Demo der Koordinaten-Umwandlung.
    """
    print("=" * 60)
    print("Koordinaten-Umwandlung Demo")
    print("=" * 60)
    
    # Erstelle Converter mit Standard-Kalibrierung
    converter = CoordinateConverter()
    
    print(f"\nKamera-Parameter:")
    print(f"  Brennweite: fx={converter.calibration.fx}, fy={converter.calibration.fy}")
    print(f"  Hauptpunkt: cx={converter.calibration.cx}, cy={converter.calibration.cy}")
    print(f"  Kamera-Offset: ({converter.calibration.camera_offset_x}, "
          f"{converter.calibration.camera_offset_y}, "
          f"{converter.calibration.camera_offset_z}) mm")
    
    # Test 1: Bildmitte mit 600 mm Tiefe
    print(f"\n--- Test 1: Bildmitte (640, 360) mit 600 mm Tiefe ---")
    world = converter.pixel_to_world(640, 360, 600, cobot_x=0, cobot_y=0, cobot_z=0)
    print(f"  Bildkoordinaten: (640, 360)")
    print(f"  Tiefe: 600 mm")
    print(f"  Weltkoordinaten: ({world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}) mm")
    
    # Test 2: Punkt mit Offset
    print(f"\n--- Test 2: Punkt (500, 300) mit 600 mm Tiefe ---")
    world = converter.pixel_to_world(500, 300, 600, cobot_x=100, cobot_y=200, cobot_z=400)
    print(f"  Bildkoordinaten: (500, 300)")
    print(f"  Tiefe: 600 mm")
    print(f"  Cobot-Position: (100, 200, 400) mm")
    print(f"  Weltkoordinaten: ({world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f}) mm")
    
    # Test 3: Umgekehrte Richtung
    print(f"\n--- Test 3: Weltkoordinaten zurück zu Bild ---")
    pixel = converter.world_to_pixel(0, 0, 600, cobot_x=0, cobot_y=0, cobot_z=0)
    if pixel[0] is not None:
        print(f"  Weltkoordinaten: (0, 0, 600)")
        print(f"  Bildkoordinaten: ({pixel[0]:.1f}, {pixel[1]:.1f})")
        print(f"  Tiefe: {pixel[2]:.1f} mm")
    else:
        print(f"  Punkt außerhalb des Bildes")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo()
