"""
Koordinaten-Umwandlung: Bildkoordinaten (Pixel) → Weltkoordinaten (mm)

Die Kamera hat einen Offset von 70 mm in negative Richtung (Z-Richtung).
"""

import numpy as np
import cv2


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
        
        # Kamera-Offset relativ zur Cobot-Base
        # Die Kamera hat einen Offset von 70 mm in NEGATIVE Richtung
        self.camera_offset_x = 0.0    # mm
        self.camera_offset_y = 0.0    # mm
        self.camera_offset_z = -70.0  # mm (NEGATIV!)
        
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
    
    def __init__(self, calibration=None):
        """
        :param calibration: CameraCalibration Objekt (oder None für Standard)
        """
        self.calibration = calibration if calibration else CameraCalibration()
    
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
        # Schritt 1: Normalisierte Bildkoordinaten berechnen
        norm_x = (pixel_x - self.calibration.cx) / self.calibration.fx
        norm_y = (pixel_y - self.calibration.cy) / self.calibration.fy
        
        # Schritt 2: 3D-Punkt in Kamera-Koordinaten berechnen
        # Kamera-Koordinaten: Z zeigt nach vorne (in die Szene)
        cam_x = norm_x * depth_mm
        cam_y = norm_y * depth_mm
        cam_z = depth_mm
        
        # Schritt 3: In Weltkoordinaten transformieren (Rotation + Offset)
        # Annahme: Kamera schaut senkrecht nach unten (Z-Achse)
        # Die Rotation ist Identität, nur Translation
        world_x_camera_frame = cam_x
        world_y_camera_frame = cam_y
        world_z_camera_frame = cam_z
        
        # Schritt 4: Kamera-Offset anwenden
        # Der Offset ist relativ zur Cobot-Base
        world_x = world_x_camera_frame + self.calibration.camera_offset_x
        world_y = world_y_camera_frame + self.calibration.camera_offset_y
        world_z = world_z_camera_frame + self.calibration.camera_offset_z
        
        # Schritt 5: Cobot-Position addieren
        # Die Koordinaten sind relativ zur Kamera, addiere die Cobot-Position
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
        
        # Kamera-Offset zurückrechnen
        cam_x -= self.calibration.camera_offset_x
        cam_y -= self.calibration.camera_offset_y
        cam_z -= self.calibration.camera_offset_z
        
        # Tiefe ist die Z-Komponente
        depth_mm = cam_z
        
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
