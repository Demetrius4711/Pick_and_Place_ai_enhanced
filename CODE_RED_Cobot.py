import json
import time
from xarm import XArmAPI
import time
import CODE_RED_Orientierung as cdo
import CODE_RED_FKT as cdf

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

def bot_move_to_pickup(arm, speed):
    arm.arm.set_servo_angle(angle=[180, 0, 0, 0, 0, 0], speed=speed, is_radian=False, wait=True)
    #x,y,z,rx,ry,rz,speed=100, acc= 50
    arm.set_position(0,470,400,0,0,0)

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

def drive_to_block(arm, x,y,z, path):
    rotation = cdo.load_rotation_from_json(path)
    arm.set_position(x,y,z,0,180,0)
    angles = arm.get_servo_angle()
    arm.set_servo_angle=[angles[0],angles[1] , angles[2], angles[3], angles[4], rotation]


def grip_block(arm):
    height = cdf.get_height_from_realsense()
    cords_at_moment = arm.get_position()
    new_height = cords_at_moment - (height +10)
    arm.set_position(cords_at_moment[0], cords_at_moment[1], new_height,cords_at_moment[3],cords_at_moment[4],cords_at_moment[5] )
    claw_controll(arm, 290)
    time.sleep(2)
    arm.set_position(cords_at_moment[0], cords_at_moment[1], height,cords_at_moment[3],cords_at_moment[4],cords_at_moment[5] )

    



if __name__ == '__main__':
    bot_init() # does connect (tested)
    arm.set_servo_angle = [60, -45, -17, 0, 61, 0] # initPosition

    
    # TODO: Image from Top
    # TODO: Initial Search Mode? -> Top Down Cam for Coordination 
    # Turtle: "On my way (back)!"

    # TODO: Target Detection to Target Block Placement
    # TODO: Pick from Target
    


    