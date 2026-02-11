import json
import time
# xarm SDK is optional for simulations; import if available
try:
    from xarm import XArmAPI
except Exception:
    XArmAPI = None
import time
import CODE_RED_Orientierung as cdo
import CODE_RED_FKT as cdf
from coord_calc import CoordinateConverter

# Bot-only Funktionen

sim = False

def bot_init():
    if sim:
        arm = XArmAPI("localhost:18333")
    else:
        arm = XArmAPI("10.0.0.227")
    
    '''
    state: Ein Integer, der den Roboterstatus beschreibt:

        1: In Bewegung (In motion) – Der Arm führt gerade einen Befehl aus.
        2: Bereit/Standby (Sleeping) – Der Arm ist bereit, hat aber keine aktiven Befehle.
        3: Pausiert (Suspended/Pausing) – Die Bewegung wurde unterbrochen.
        4: Stop (Stopping) – Der Arm hält an oder ist gestoppt.
        5: Systemstatus – Tritt oft nach Einstellungsänderungen auf; erfordert set_state(0) zum Fortfahren. 
    '''
   

    if arm.get_state()[0] == 0:
        print("bot is already configured")

    elif arm.connected:
        print("Arm is connected")
        arm.motion_enable(enable=True)
        arm.set_mode(0)
        arm.set_state(state= 0)
        print("Arm is ready")
    else:
        print ("Arm is not connected check ip or connection")
        return arm
    
def bot_stop(arm):
    if arm.connected:
        arm.disconnect()
    else:
        print("bot is already offline")

def bot_move_to_pickup(arm, speed=100):
    """Bewege den Arm in eine Pickup-Startposition.

    :param arm: XArmAPI-Instanz
    :param speed: Geschwindigkeit für Servo-/Position-Befehle
    """
    try:
        # Setze Servo-Winkel robust (einige SDK-Versionen erlauben named args)
        arm.set_servo_angle([180, 0, 0, 0, 0, 0], speed=speed, is_radian=False, wait=True)
    except Exception as e:
        print(f"Warnung: set_servo_angle fehlgeschlagen: {e}")

    try:
        # Fahre zu einer sicheren Pickup-Position über dem Tisch
        arm.set_position(0, 470, 400, 0, 0, 0, speed=speed, wait=True)
    except Exception as e:
        print(f"Warnung: set_position fehlgeschlagen: {e}")

def claw_controll(arm, setclaw):
    status_gripper = arm.get_gripper_status()
    if status_gripper is True:
        arm.set_gripper_position(setclaw)
    else:
        arm.set_gripper_mode(0)
        arm.set_gripper_enable(True)
        arm.set_gripper_speed(5000)
        arm.set_gripper_position(setclaw)
    

# externalize
def get_coordinates(json_path):
    """
    Liest die Koordinaten an Index 0 aus einer JSON-Datei und gibt sie zurück.
    Falls etwas schiefgeht (z. B. Datei nicht da, falsches Format), gibt sie None zurück.
    Keine Fehlermeldungen, keine Ausgaben – nur Rückgabe von Daten oder None.
    
    :param json_path: Pfad zur JSON-Datei
    :return: Liste der Koordinaten (z. B. [x1, y1, x2, y2]) oder None
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        
        # Prüfe, ob data eine Liste ist und mindestens ein Element hat
        if isinstance(data, list) and len(data) > 0:
            return data[0]  # Gibt die Koordinaten an Index 0 zurück
    except:
        # Bei jedem Fehler: einfach None zurückgeben – keine Meldung
        pass
    
    return None  # Standardfall: nichts gefunden

def transform_coordinates(coords, arm):
    """
    Transformiert Koordinaten des Objekts in Roboter-System.
    
    :param coords: Koordinaten des Objekts (x, y, z)
    :param arm: XArmAPI-Instanz
    :return: Koordinaten im Roboter-System
    """
    # Aktuelle Roboterposition abfragen
    robot_pos = arm.get_position()
    if robot_pos is None:
        print("Fehler: Roboterposition nicht verfügbar")
        return None

    # Offset für Kralle (z. B. 5 cm hinter der Kamera)
    claw_offset = 5  # cm

    # Transformiere Koordinaten
    x = coords[0] - robot_pos[0]  # x-Achse
    y = coords[1] - robot_pos[1] + claw_offset  # y-Achse + Offset
    z = coords[2] - robot_pos[2]  # z-Achse

    return (x, y, z)

'''
Needs real world testing
'''

def drive_to_block(arm, x, y, z, path):
    """Fahre zu (x,y,z) und setze die Greifer-Rotation basierend auf gespeicherter Rotation.

    :param arm: XArmAPI-Instanz
    :param x,y,z: Zielkoordinaten in mm
    :param path: Pfad zur Rotation (JSON)
    """
    rotation = cdo.load_rotation_from_json(path)

    try:
        arm.set_position(x, y, z, 0, 180, 0, wait=True)
    except Exception as e:
        print(f"Warnung: set_position fehlgeschlagen: {e}")

    try:
        angles = arm.get_servo_angle()
        new_angles = [angles[0], angles[1], angles[2], angles[3], angles[4], rotation]
        arm.set_servo_angle(new_angles, is_radian=False, wait=True)
    except Exception as e:
        print(f"Warnung: servo-angle setzen fehlgeschlagen: {e}")


def pick_and_lift_block(arm, x, y, z, approach_offset=50, grip_pos=290, lift_height=100, speed=200):
    """Greife Block an (x,y,z) und hebe ihn an.

    :param arm: XArmAPI-Instanz
    :param x,y,z: Ziel-Koordinaten in mm (Roboter-/Welt-Referenz)
    :param approach_offset: mm über Block zum Anfahren
    :param grip_pos: Gripper-Position zum Schließen
    :param lift_height: mm zum Anheben nach dem Greifen
    :param speed: Bewegungs-Geschwindigkeit
    :return: True bei Erfolg
    """
    if arm is None:
        print("Fehler: Arm ist None")
        return False

    # 1) Fahre über den Block
    try:
        arm.set_position(x, y, z + approach_offset, 0, 180, 0, speed=speed, wait=True)
    except Exception as e:
        print(f"Fehler beim Anfahren über Block: {e}")
        return False

    # 2) Senke ab
    try:
        arm.set_position(x, y, z, 0, 180, 0, speed=max(10, int(speed/2)), wait=True)
    except Exception as e:
        print(f"Fehler beim Absenken: {e}")
        return False

    # Kurze Pause
    time.sleep(0.5)

    # 3) Greife
    try:
        claw_controll(arm, grip_pos)
    except Exception as e:
        print(f"Fehler beim Greifen: {e}")
        return False

    time.sleep(1)

    # 4) Hebe an
    try:
        arm.set_position(x, y, z + lift_height, 0, 180, 0, speed=speed, wait=True)
    except Exception as e:
        print(f"Fehler beim Anheben: {e}")
        return False

    return True


def grip_block(arm, x=None, y=None, grip_pos=290, lift_height=100):
    """Wrapper: Ermittelt Höhe per RealSense (falls x,y gegeben) und greift das Objekt.

    Verwendung: grip_block(arm, x=640, y=360)
    """
    if x is None or y is None:
        print("Fehler: Bitte Ziel-Koordinaten x und y angeben")
        return False

    # Hole Tiefe vom Sensor (in mm)
    z = cdf.get_height_from_realsense(int(x), int(y))
    if z is None:
        print("Fehler: Tiefe konnte nicht ermittelt werden")
        return False

    return pick_and_lift_block(arm, x, y, z, approach_offset=50, grip_pos=grip_pos, lift_height=lift_height)




    



if __name__ == '__main__':
    bot_init() # does connect (tested)
    arm.set_servo_angle = [60, -45, -17, 0, 61, 0] # initPosition

    
    # TODO: Image from Top
    # TODO: Initial Search Mode? -> Top Down Cam for Coordination 
    # Turtle: "On my way (back)!"

    # TODO: Target Detection to Target Block Placement
    # TODO: Pick from Target
    


    