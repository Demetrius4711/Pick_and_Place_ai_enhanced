"""
Block-Erkennung und Greifen mit XArm6 Cobot
- Dynamische Pipeline-Anpassung basierend auf Tiefendaten
- Greif-Steuerung mit XArm SDK
"""

import numpy as np
from coord_calc import CoordinateConverter
import json
import cv2


class BlockDetectionPipeline:
    """
    Adaptive Pipeline für Block-Erkennung basierend auf Tiefendaten.
    Stellt die Tiefenbereichs-Filter automatisch ein.
    """
    
    def __init__(self):
        """Initialisiere Pipeline-Parameter."""
        # Tiefenbereichs-Parameter (in mm)
        self.min_depth = 600
        self.max_depth = 700
        
        # Kontur-Parameter
        self.min_contour_area = 1000
        self.max_contour_area = 50000
        
        # Kanten-Erkennungs-Parameter
        self.edge_threshold1 = 40
        self.edge_threshold2 = 100
        
        # Adaptive Parameter basierend auf Statistiken
        self.is_adaptive = True
    
    def analyze_depth_statistics(self, depth_image, mask=None):
        """
        Analysiere Tiefenverteilung im Bild.
        
        :param depth_image: Tiefenbild (mm)
        :param mask: Optionale Maske für ROI
        :return: Dict mit Statistiken
        """
        if mask is not None:
            depth_data = depth_image[mask > 0]
        else:
            depth_data = depth_image[depth_image > 0]
        
        if len(depth_data) == 0:
            return None
        
        stats = {
            'mean': np.mean(depth_data),
            'median': np.median(depth_data),
            'std': np.std(depth_data),
            'min': np.min(depth_data),
            'max': np.max(depth_data),
            'percentile_25': np.percentile(depth_data, 25),
            'percentile_75': np.percentile(depth_data, 75),
        }
        
        return stats
    
    def auto_adjust_depth_range(self, depth_image, margin_mm=50):
        """
        Berechne automatisch den Tiefenbereich basierend auf Objekt-Positionen.
        
        :param depth_image: Tiefenbild
        :param margin_mm: Sicherheitsmarge um erkannte Objekte
        :return: (min_depth, max_depth)
        """
        # Versuche zusätzlich die Tisch-Ebene zu schätzen
        try:
            plane = self.estimate_table_plane(depth_image)
            if plane is not None:
                # plane: (a,b,c,d)
                self.last_plane = plane
                # Bestimme ungefähren mittleren Tischabstand (Z) als Median der Inlier-Zs
                # Falls gewünscht, könnte hier eine robustere Schätzung folgen
                stats = self.analyze_depth_statistics(depth_image)
            else:
                stats = self.analyze_depth_statistics(depth_image)
        except Exception:
            stats = self.analyze_depth_statistics(depth_image)

        if stats is None:
            return self.min_depth, self.max_depth

        # Verwende den 25-75 Perzentil-Bereich mit Margin
        adjusted_min = max(stats['percentile_25'] - margin_mm, 100)  # Mindestens 100 mm
        adjusted_max = stats['percentile_75'] + margin_mm

        print(f"Auto-Depth-Range: {adjusted_min:.0f} - {adjusted_max:.0f} mm")
        print(f"  Tiefenstatistik: mean={stats['mean']:.0f}, std={stats['std']:.0f}")

        return adjusted_min, adjusted_max

    def estimate_table_plane(self, depth_image, intrinsics=None, roi=None,
                             n_samples=6000, iterations=1200, dist_thresh=8.0):
        """
        Schätze die Ebene des Tisches mittels RANSAC auf der Tiefenbild-Punktwolke.

        :param depth_image: Tiefenbild (mm)
        :param intrinsics: CameraCalibration Objekt (optional)
        :param roi: tuple (y0,y1,x0,x1) um ROI einzugrenzen
        :param n_samples: maximale Anzahl an Punkten für RANSAC
        :param iterations: RANSAC Iterationen
        :param dist_thresh: maximale Distanz (mm) um als Inlier zu gelten
        :return: (a,b,c,d) Ebenen-Parameter oder None
        """
        # Lazy load calibration
        try:
            calib = CoordinateConverter().calibration
        except Exception:
            return None

        h, w = depth_image.shape
        y0, y1, x0, x1 = (0, h, 0, w) if roi is None else roi

        # Auswahl gültiger Punkte
        ys, xs = np.where((depth_image > 0)[y0:y1, x0:x1])
        if len(xs) == 0:
            return None

        xs = xs + x0
        ys = ys + y0
        zs = depth_image[ys, xs].astype(np.float32)

        # Sample Punkte falls zu viele vorhanden
        pts_idx = np.arange(len(xs))
        if len(pts_idx) > n_samples:
            pts_idx = np.random.choice(pts_idx, n_samples, replace=False)

        xs_s = xs[pts_idx]
        ys_s = ys[pts_idx]
        zs_s = zs[pts_idx]

        # Konvertiere zu Kamerakoordinaten
        X = (xs_s - calib.cx) * zs_s / calib.fx
        Y = (ys_s - calib.cy) * zs_s / calib.fy
        Z = zs_s
        P = np.stack([X, Y, Z], axis=1)

        best_inliers = None
        best_count = 0
        best_plane = None

        for _ in range(iterations):
            if P.shape[0] < 3:
                break
            i = np.random.choice(P.shape[0], 3, replace=False)
            p0, p1, p2 = P[i]
            v1 = p1 - p0
            v2 = p2 - p0
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                continue
            a, b, c = normal / norm
            d = -np.dot([a, b, c], p0)

            # Berechne Abstände aller Punkte
            dist = np.abs((P @ np.array([a, b, c]) + d))
            inliers = dist < dist_thresh
            count = np.sum(inliers)
            if count > best_count:
                best_count = int(count)
                best_inliers = inliers
                best_plane = (a, b, c, d)

        # Require a reasonable number of inliers for a robust plane fit
        if best_plane is None or best_count < 200:
            return None

        # Verfeinere Ebenen-Fit mittels aller Inlier (LS)
        inlier_pts = P[best_inliers]
        # Fit plane via SVD: plane normal is last singular vector of centered points
        centroid = inlier_pts.mean(axis=0)
        uu, ss, vv = np.linalg.svd(inlier_pts - centroid)
        normal = vv[-1, :]
        a, b, c = normal / np.linalg.norm(normal)
        d = -np.dot(normal, centroid)

        self.last_plane = (a, b, c, d)
        print(f"Gefundene Tisch-Ebene: normal=({a:.3f},{b:.3f},{c:.3f}), d={d:.1f}, inliers={best_count}")
        return (a, b, c, d)

    def height_map_from_plane(self, depth_image, plane_params):
        """Berechne pro-Pixel Höhe über der Ebene (in mm).
        
        Die Höhe ist immer positiv für Objekte, die näher zur Kamera sind als die Ebene.
        Dies wird erreicht, indem der Normalenvektor konsistent zur Kamera zeigt (negativer Z-Anteil).
        """
        if plane_params is None:
            return None
        a, b, c, d = plane_params
        
        # WICHTIG: Stelle sicher, dass die Normale zur Kamera zeigt (c sollte negativ sein,
        # da die Kamera bei Z=0 ist und der Tisch bei positivem Z liegt)
        # Wenn c > 0, flippe die gesamte Ebenengleichung
        if c > 0:
            a, b, c, d = -a, -b, -c, -d
        
        calib = CoordinateConverter().calibration
        h, w = depth_image.shape

        ys, xs = np.where(depth_image > 0)
        zs = depth_image[ys, xs].astype(np.float32)
        X = (xs - calib.cx) * zs / calib.fx
        Y = (ys - calib.cy) * zs / calib.fy
        Z = zs
        pts = np.stack([X, Y, Z], axis=1)
        numer = (pts @ np.array([a, b, c]) + d)
        denom = np.linalg.norm(np.array([a, b, c]))
        heights = numer / denom

        height_map = np.full(depth_image.shape, np.nan, dtype=np.float32)
        height_map[ys, xs] = heights
        return height_map

    def height_mask_from_plane(self, depth_image, plane_params, h_min=12, h_max=200,
                               morph_kernel=(7,7), min_area=1500):
        """Erzeuge Binärmaske für Objekte mit Höhe in [h_min,h_max] über Tabelle.

        Standardwerte sind strenger (höheres h_min, größeres morph_kernel und min_area),
        um kleine Tischartefakte zu vermeiden.
        """
        hm = self.height_map_from_plane(depth_image, plane_params)
        if hm is None:
            return None

        mask = np.zeros(depth_image.shape, dtype=np.uint8)
        valid = ~np.isnan(hm)
        mask[valid & (hm >= h_min) & (hm <= h_max)] = 255

        # Morphologische Nachbearbeitung (gröberes Kernel zur Eliminierung feiner Artefakte)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

        # Connected components: entferne kleine Flächen
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        out_mask = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                out_mask[labels == i] = 255

        return out_mask
    
    def adjust_contour_area(self, object_count):
        """
        Passe Kontur-Größen automatisch an basierend auf erwarteter Anzahl.
        
        :param object_count: Erwartete Anzahl von Objekten
        """
        if object_count > 5:
            # Viele kleine Objekte
            self.min_contour_area = 500
        elif object_count <= 1:
            # Ein großes Objekt
            self.min_contour_area = 2000
        else:
            # Standard
            self.min_contour_area = 1000
    
    def get_depth_range(self):
        """Gebe aktuelle Tiefenbereich zurück."""
        return (self.min_depth, self.max_depth)
    
    def set_depth_range(self, min_depth, max_depth):
        """Stelle Tiefenbereich manuell ein."""
        self.min_depth = min_depth
        self.max_depth = max_depth
        print(f"Tiefenbereich gesetzt: {min_depth} - {max_depth} mm")
    
    def print_settings(self):
        """Zeige aktuelle Einstellungen."""
        print("=" * 60)
        print("Pipeline-Einstellungen")
        print("=" * 60)
        print(f"Tiefenbereich: {self.min_depth} - {self.max_depth} mm")
        print(f"Kontur-Fläche: {self.min_contour_area} - {self.max_contour_area} px")
        print(f"Kanten-Schwelle: {self.edge_threshold1} - {self.edge_threshold2}")
        print("=" * 60)


class XArmBlockGripper:
    """
    Steuerung zum Greifen und Manipulieren von Blöcken mit XArm6.
    
    Abhängigkeiten: pip install xarm-sdk
    """
    
    def __init__(self, ip_address="10.0.0.227", enable_auto_connect=True):
        """
        Initialisiere XArm-Verbindung.
        
        :param ip_address: IP-Adresse des XArm6
        :param enable_auto_connect: Automatisch verbinden
        """
        self.ip_address = ip_address
        self.arm = None
        self.converter = CoordinateConverter()
        
        # Greifer-Parameter
        self.gripper_open_pos = 0     # Offen
        self.gripper_close_pos = 1000  # Geschlossen
        self.gripper_speed = 2000
        self.gripper_force = 500
        
        # Bewegungs-Parameter (langsam & sicher)
        self.move_speed = 50           # mm/s
        self.move_acceleration = 100   # mm/s²
        
        # Greif-Position Offsets (relativ zum Block-Mittelpunkt)
        self.grasp_height_above = 30   # mm über dem Block
        self.safe_height = 200         # mm Anhebe-Höhe
        
        if enable_auto_connect:
            self.connect()
    
    def connect(self):
        """Verbinde mit XArm6 und initialisiere für Bewegung."""
        try:
            from xarm.wrapper import XArmAPI
            
            self.arm = XArmAPI(self.ip_address)
            
            # Warte bis Arm bereit ist
            import time
            time.sleep(1)
            
            # Fehler aus vorherigen Läufen bereinigen
            self.arm.clean_error()
            self.arm.clean_warn()
            
            # Aktiviere Arm und setze Modus für Bewegung
            code = self.arm.motion_enable(enable=True)
            if code != 0:
                print(f"⚠️  Fehler beim Aktivieren des Arms: {code}")
            
            # WICHTIG: set_mode(0) und set_state(0) sind erforderlich!
            # Mode 0 = Position control mode
            code = self.arm.set_mode(0)
            if code != 0:
                print(f"⚠️  Fehler beim Setzen des Modus: {code}")
            
            # State 0 = Arm bereit für Bewegung
            code = self.arm.set_state(state=0)
            if code != 0:
                print(f"⚠️  Fehler beim Setzen des Status: {code}")
            
            time.sleep(0.5)  # Kurz warten bis Arm bereit
            
            print(f"✓ Verbunden mit XArm6 auf {self.ip_address}")
            self.print_arm_state()
            
            return True
            
        except ImportError:
            print("✗ XArm SDK nicht installiert: pip install xarm-sdk")
            self.arm = None
            return False
        except Exception as e:
            print(f"✗ Fehler beim Verbinden: {e}")
            self.arm = None
            return False
    
    def disconnect(self):
        """Trenne Verbindung vom XArm."""
        if self.arm:
            self.arm.disconnect()
            print("Verbindung getrennt")
    
    def get_current_position(self):
        """Lese aktuelle Cobot-Position aus Roboter-Feedback.
        
        :return: (x, y, z) Tuple oder (0, 0, 0) falls Fehler
        """
        if not self.arm:
            print("⚠️  Arm nicht verbunden - kann Position nicht auslesen")
            return (0, 0, 0)
        
        try:
            position = self.arm.position
            if position and len(position) >= 3:
                cobot_x, cobot_y, cobot_z = float(position[0]), float(position[1]), float(position[2])
                print(f"✓ Aktuelle Cobot-Position aus Feedback: X={cobot_x:.1f}, Y={cobot_y:.1f}, Z={cobot_z:.1f}")
                return (cobot_x, cobot_y, cobot_z)
            else:
                print("⚠️  Position ungültig")
                return (0, 0, 0)
        except Exception as e:
            print(f"⚠️  Fehler beim Auslesen der Position: {e}")
            return (0, 0, 0)
    
    def print_arm_state(self):
        """Zeige Arm-Status."""
        if not self.arm:
            return
        
        try:
            # Lese aktuelle Position
            position = self.arm.position
            print(f"Aktuelle Position: X={position[0]:.1f}, Y={position[1]:.1f}, Z={position[2]:.1f}")
            print(f"                  RX={position[3]:.1f}, RY={position[4]:.1f}, RZ={position[5]:.1f}")
        except:
            pass
    
    def open_gripper(self):
        """Öffne den Greifer."""
        if not self.arm:
            print("Arm nicht verbunden")
            return False
        import time
        try:
            print("🖐️  Öffne Greifer...")
            self.arm.set_gripper_mode(0)
            self.arm.set_gripper_enable(True)
            self.arm.set_gripper_speed(self.gripper_speed)
            code = self.arm.set_gripper_position(self.gripper_open_pos, wait=True)
            if code != 0:
                print(f"⚠️  Gripper open code={code}")
            time.sleep(0.5)
            # WICHTIG: Arm-Modus nach Gripper-Befehl wiederherstellen
            self.arm.set_mode(0)
            self.arm.set_state(0)
            time.sleep(0.3)
            print("      ✓ Greifer offen, Arm-Modus wiederhergestellt")
            return True
        except Exception as e:
            print(f"Fehler beim Öffnen des Greifers: {e}")
            return False
    
    def close_gripper(self):
        """Schließe den Greifer."""
        if not self.arm:
            print("Arm nicht verbunden")
            return False
        import time
        try:
            print("🖐️  Schließe Greifer...")
            self.arm.set_gripper_mode(0)
            self.arm.set_gripper_enable(True)
            self.arm.set_gripper_speed(self.gripper_speed)
            code = self.arm.set_gripper_position(self.gripper_close_pos, wait=True)
            if code != 0:
                print(f"⚠️  Gripper close code={code}")
            time.sleep(0.5)
            # WICHTIG: Arm-Modus nach Gripper-Befehl wiederherstellen
            self.arm.set_mode(0)
            self.arm.set_state(0)
            time.sleep(0.3)
            print("      ✓ Greifer geschlossen, Arm-Modus wiederhergestellt")
            return True
        except Exception as e:
            print(f"Fehler beim Schließen des Greifers: {e}")
            return False
    
    def move_to_position(self, x, y, z, rx=None, ry=None, rz=None, wait=True):
        """
        Fahre zu absoluter Position.
        
        :param x, y, z: Position in mm
        :param rx, ry, rz: Rotation (optional)
        :param wait: Warte bis Bewegung abgeschlossen
        """
        if not self.arm:
            print("Arm nicht verbunden")
            return False
        
        try:
            # Verwende aktuelle Rotation falls nicht angegeben
            if rx is None or ry is None or rz is None:
                current_pos = self.arm.position
                rx = rx if rx is not None else current_pos[3]
                ry = ry if ry is not None else current_pos[4]
                rz = rz if rz is not None else current_pos[5]
            
            print(f"➡️  Fahre zu Position: ({x:.1f}, {y:.1f}, {z:.1f}) | Rotation: ({rx:.1f}, {ry:.1f}, {rz:.1f})")
            
            # Sicherstellen dass Arm bereit ist
            self._ensure_ready()
            
            # XArm SDK erwartet separate x,y,z,roll,pitch,yaw Parameter
            code = self.arm.set_position(
                x=float(x), y=float(y), z=float(z),
                roll=float(rx), pitch=float(ry), yaw=float(rz),
                speed=self.move_speed,
                mvacc=self.move_acceleration,
                wait=wait
            )
            
            if code != 0:
                print(f"⚠️  set_position code={code}, versuche Error-Clear + Retry...")
                self._ensure_ready()
                code = self.arm.set_position(
                    x=float(x), y=float(y), z=float(z),
                    roll=float(rx), pitch=float(ry), yaw=float(rz),
                    speed=self.move_speed,
                    mvacc=self.move_acceleration,
                    wait=wait
                )
                if code != 0:
                    print(f"❌ Bewegung fehlgeschlagen (code={code})")
                    return False
            
            return True
            
        except Exception as e:
            print(f"Fehler bei Bewegung: {e}")
            return False
    
    def _ensure_ready(self):
        """Stellt sicher, dass der Arm bereit für Bewegungen ist.
        Bereinigt Fehler und setzt Modus/State falls nötig."""
        if not self.arm:
            return
        import time
        # Prüfe ob Arm im Fehlerzustand
        err_code = self.arm.error_code
        warn_code = self.arm.warn_code
        state = self.arm.state
        
        if err_code != 0 or warn_code != 0 or state not in (0, 1):
            print(f"  🔧 Arm-Status: error={err_code}, warn={warn_code}, state={state} → bereinige...")
            self.arm.clean_error()
            self.arm.clean_warn()
            self.arm.motion_enable(enable=True)
            self.arm.set_mode(0)
            self.arm.set_state(state=0)
            time.sleep(0.5)
    
    def grasp_block(self, block_center_x, block_center_y, block_depth_mm, 
                    cobot_x=0, cobot_y=0, cobot_z=0, lift_height=100,
                    block_angle=0.0):
        """
        Greife einen Block und hebe ihn an.
        Der Greifer richtet sich nach der erkannten Block-Orientierung aus.
        
        :param block_center_x: Block-Mittelpunkt X (Pixel)
        :param block_center_y: Block-Mittelpunkt Y (Pixel)
        :param block_depth_mm: Block-Tiefe vom Sensor (mm)
        :param cobot_x, cobot_y, cobot_z: Aktuelle Cobot-Position
        :param lift_height: Höhe zum Hochheben (mm)
        :param block_angle: Erkannter Block-Winkel in Grad (aus minAreaRect)
        
        :return: True bei Erfolg
        """
        if not self.arm:
            print("Arm nicht verbunden")
            return False
        
        print("\n" + "=" * 60)
        print("🎯 Starte Block-Greif-Sequenz")
        print("=" * 60)
        
        import time
        try:
            # Arm in sauberen Zustand versetzen
            self._ensure_ready()
            
            # Startposition merken (zum Zurückfahren am Ende)
            start_pos = self.arm.position  # [x, y, z, rx, ry, rz]
            print(f"      Startposition: ({start_pos[0]:.1f}, {start_pos[1]:.1f}, {start_pos[2]:.1f})")
            
            # Greifer-Orientierung berechnen
            # RX=180 (nach unten schauen), RY=0
            # block_angle = Orientierung der LANGEN Achse
            # +90° damit Greifklauen QUER zur langen Achse greifen
            grasp_rx = 180.0
            grasp_ry = 0.0
            grasp_rz = block_angle + 90.0
            
            # Greifer-Symmetrie: normiere auf [-90°, 90°]
            while grasp_rz > 90:
                grasp_rz -= 180
            while grasp_rz < -90:
                grasp_rz += 180
            
            print(f"      Block-Winkel (lange Achse): {block_angle:.1f}°")
            print(f"      Greifer-RZ (quer + Symmetrie): {grasp_rz:.1f}°")
            
            # Konvertiere Bildkoordinaten zu Weltkoordinaten
            print("\n[0/5] Konvertiere Koordinaten...")
            world_x, world_y, world_z = self.converter.pixel_to_world(
                block_center_x, block_center_y, block_depth_mm,
                cobot_x, cobot_y, cobot_z
            )
            print(f"      Block-Position: ({world_x:.1f}, {world_y:.1f}, {world_z:.1f})")
            
            # Sicherheitscheck: Z darf nicht zu tief sein
            if world_z < -10:
                print(f"❌ Z-Wert {world_z:.1f} mm zu niedrig — Abbruch (Kollisionsgefahr)!")
                return False
            
            # Schritt 1: Öffne Greifer ZUERST (bevor sich der Arm bewegt)
            print("\n[1/5] Öffne Greifer...")
            if not self.open_gripper():
                print("❌ Greifer konnte nicht geöffnet werden")
                return False
            
            # Schritt 2: Fahre über dem Block (sichere Höhe) MIT Orientierung
            print("\n[2/5] Fahre über dem Block (sichere Höhe)...")
            approach_height = max(world_z + self.safe_height, 100)
            if not self.move_to_position(world_x, world_y, approach_height,
                                         rx=grasp_rx, ry=grasp_ry, rz=grasp_rz):
                print("❌ Konnte nicht über Block fahren")
                return False
            
            # Schritt 3: Senke auf Greif-Annäherung (knapp über Block)
            print(f"\n[3/5] Senke auf {self.grasp_height_above}mm über Block...")
            grasp_approach_z = world_z + self.grasp_height_above
            if not self.move_to_position(world_x, world_y, grasp_approach_z,
                                         rx=grasp_rx, ry=grasp_ry, rz=grasp_rz):
                print("❌ Konnte nicht auf Annäherungshöhe senken")
                return False
            
            time.sleep(0.3)
            
            # Schritt 4: Senke auf Block-Oberfläche und greife
            print("\n[4/5] Senke auf Block und greife...")
            if not self.move_to_position(world_x, world_y, world_z,
                                         rx=grasp_rx, ry=grasp_ry, rz=grasp_rz):
                print("❌ Konnte nicht auf Block-Höhe senken")
                return False
            
            time.sleep(0.3)
            
            if not self.close_gripper():
                print("❌ Greifer konnte nicht geschlossen werden")
                return False
            
            time.sleep(0.5)
            
            # Schritt 5: Hebe Block an
            print(f"\n[5/6] Hebe Block um {lift_height} mm an...")
            lift_position_z = world_z + lift_height
            if not self.move_to_position(world_x, world_y, lift_position_z,
                                         rx=grasp_rx, ry=grasp_ry, rz=grasp_rz):
                print("❌ Konnte Block nicht anheben")
                return False
            
            # Schritt 6: Zurück zur Startposition
            print(f"\n[6/6] Fahre zurück zur Startposition...")
            if not self.move_to_position(start_pos[0], start_pos[1], start_pos[2],
                                         rx=start_pos[3], ry=start_pos[4], rz=start_pos[5]):
                print("⚠️  Konnte nicht zur Startposition zurückfahren")
            
            print("\n✓ Block erfolgreich gegriffen und angehoben!")
            print("=" * 60 + "\n")
            
            return True
            
        except Exception as e:
            print(f"\n✗ Fehler bei Greif-Sequenz: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def release_block(self):
        """Lasse den Block los."""
        print("\n🖐️  Lasse Block los...")
        return self.open_gripper()
    
    def move_to_safe_position(self):
        """Fahre zu sicherer Home-Position."""
        print("\n🏠 Fahre zu Home-Position...")
        return self.move_to_position(0, 0, 400, rx=180, ry=0, rz=0)


def demo_pipeline():
    """Demo der Pipeline-Anpassung."""
    print("=" * 60)
    print("Pipeline-Anpassungs Demo")
    print("=" * 60)
    
    pipeline = BlockDetectionPipeline()
    pipeline.print_settings()
    
    # Simuliere Tiefenbild
    print("\nSimuliere Tiefenbild mit Objekten...")
    depth_image = np.random.randint(650, 700, (720, 1280))
    
    # Analysiere und passe an
    stats = pipeline.analyze_depth_statistics(depth_image)
    print(f"\nTiefenstatistiken:")
    for key, value in stats.items():
        print(f"  {key}: {value:.1f}")
    
    # Auto-Anpassung
    min_d, max_d = pipeline.auto_adjust_depth_range(depth_image)
    pipeline.set_depth_range(min_d, max_d)
    pipeline.print_settings()


def demo_gripper():
    """Demo der XArm-Steuerung."""
    print("=" * 60)
    print("XArm Greifer Demo")
    print("=" * 60)
    
    # Verbinde mit Arm (oder Demo-Modus wenn nicht erreichbar)
    gripper = XArmBlockGripper(ip_address="10.0.0.227")
    
    if gripper.arm is None:
        print("\n⚠️  Arm nicht erreichbar - Demo-Modus")
        print("Beispiel-Aufruf:")
        print("  gripper.grasp_block(")
        print("      block_center_x=640,      # Bildmitte X")
        print("      block_center_y=360,      # Bildmitte Y")
        print("      block_depth_mm=650,      # Tiefe vom Sensor")
        print("      cobot_x=100, cobot_y=200, cobot_z=400,  # Cobot-Position")
        print("      lift_height=100          # Anhebekraft")
        print("  )")
        return
    
    # Beispiel: Greife Block in Bildmitte
    success = gripper.grasp_block(
        block_center_x=640,
        block_center_y=360,
        block_depth_mm=650,
        cobot_x=0,
        cobot_y=0,
        cobot_z=0,
        lift_height=100
    )
    
    if success:
        print("✓ Demo erfolgreich!")
        
        # Fahre Home
        gripper.move_to_safe_position()
    
    gripper.disconnect()


if __name__ == "__main__":
    print("\nWähle Demo:\n  1 = Pipeline\n  2 = Gripper\n")
    choice = input("Eingabe: ").strip()
    
    if choice == "1":
        demo_pipeline()
    elif choice == "2":
        demo_gripper()
    else:
        print("Ungültige Eingabe")
