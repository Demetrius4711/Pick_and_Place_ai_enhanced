#!/usr/bin/env python3
"""
Sicherer Greif-Test basierend auf Detektion.

Ablauf:
 1) Starte Erkennung (kurz, ohne Greifer) um `STORAGE/block_info.json` zu füllen
 2) Wenn ein Block gefunden wird, verbinde den XArm (kein Bewegung vorab)
 3) Konfiguriere schonende Parameter und führe einen Greifversuch des ersten Blocks durch

WARNUNG: Dieses Skript bewegt den Roboter! Stelle sicher, dass sich niemand in Reichweite befindet.
"""
import time
import json
import os
import sys

# Make project root importable when running this script directly
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cam_pipeline import CamCall
from block_gripper import XArmBlockGripper


def run_detection(duration=8):
    print(f"Starte Erkennung für {duration}s (kein Greifer)...")
    CamCall(S=duration, filterdepth=(100,700), enable_gripper=False, cobot_position=(0,0,0))


def load_first_block(path='STORAGE/block_info.json'):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        if not data:
            return None
        return data[0]
    except Exception as e:
        print('Fehler beim Laden der Blockinfo:', e)
        return None


def safe_grasp_block(block):
    print('\nStarte sicheren Greifversuch (kein vorheriger Positionstest).')
    gripper = XArmBlockGripper(enable_auto_connect=True)
    if gripper.arm is None:
        print('Arm konnte nicht verbunden werden. Abbruch.')
        return False

    # Reduziere Kräfte/Geschwindigkeiten für sicheren Test
    gripper.gripper_force = 200
    gripper.gripper_speed = 1000
    gripper.move_speed = 50
    gripper.move_acceleration = 100
    gripper.grasp_height_above = 40

    # Lese Pixel-Koord
    center = block.get('center')
    if isinstance(center, (list, tuple)):
        px, py = float(center[0]), float(center[1])
    else:
        try:
            px = float(center)
            py = px
        except Exception:
            print('Ungültige Center-Daten:', center)
            gripper.disconnect()
            return False

    # Versuche Tiefenwert vom JSON (falls vorhanden)
    depth_mm = block.get('depth') or block.get('z')
    if depth_mm is None:
        print('Kein Depth-Wert in JSON, versuche mittleren Filterdepth als Fallback (400 mm)')
        depth_mm = 400
    try:
        depth_mm = int(depth_mm)
    except:
        depth_mm = 400

    print(f"Greife Block-ID={block.get('id')} bei Pixel=({px:.1f},{py:.1f}), Tiefe~{depth_mm}mm")

    ok = gripper.grasp_block(
        block_center_x=px,
        block_center_y=py,
        block_depth_mm=depth_mm,
        cobot_x=0,
        cobot_y=0,
        cobot_z=0,
        lift_height=60
    )

    if ok:
        print('Greifversuch erfolgreich — fahre Home und trenne Verbindung.')
        gripper.move_to_safe_position()
    else:
        print('Greifversuch fehlgeschlagen. Bitte prüfen.')

    gripper.disconnect()
    return ok


if __name__ == '__main__':
    print('ACHTUNG: Stelle sicher, dass niemand in Reichweite des Arms ist.')
    input('Wenn bereit, Enter drücken...')

    run_detection(duration=8)
    time.sleep(0.5)
    block = load_first_block()
    if block is None:
        print('Kein Block erkannt. Stelle einen Block auf den Tisch und versuche es erneut.')
        exit(1)

    print('Erkannter Block:', block)

    # Bestätige vor Bewegung
    confirm = input('Greifer verbinden und sicheren Greifversuch starten? (j/n): ').strip().lower()
    if confirm not in ('j', 'y'):
        print('Abgebrochen durch Benutzer.')
        exit(0)

    safe_grasp_block(block)
