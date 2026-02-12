
'''
Helper Funktionen für die Berechnung der Orientierung
JSON save/update

'''

import cv2
import numpy as np
import json
import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo



"""
def calculate_block_orientation_vektor(path_json_contours, path_json_moments):
    

    contours = cdf.load_contours_from_json(path_json_contours)
    moments = cdf.load_centroids_from_json(path_json_moments)

    cx = moments["cx"]
    cy = moments["cy"]
    
    # Minimales Rechteck
    rect = cv2.minAreaRect(contours)
    width, height = rect[1]
    angle = rect[2]
    
    # Korrigiere Winkel 
    if angle < -45:
        corrected_angle = 90 + angle
    else:
        corrected_angle = angle
    
    # Berechne die Hauptachse (Hauptrichtung)
    # Winkel in Bogenmaß
    angle_rad = np.radians(corrected_angle)
    
    # Hauptachsen-Vektoren
    main_axis_x = np.cos(angle_rad)
    main_axis_y = np.sin(angle_rad)
    
    return {
        'id': contours['id'],
        'center': (cx, cy),
        'angle': corrected_angle,
        'main_axis_x': main_axis_x,
        'main_axis_y': main_axis_y,
        'width': width,
        'height': height,
        'rotation_vector': [main_axis_x, main_axis_y]  # Für Cobot-Steuerung
    }
"""
import cv2
import numpy as np
import json

def calculate_block_orientation_vektor(contours_analys, path_json_moments):
    results = []

    try:
        # Lade vollständige Zentroid-Daten
        moments_data = cdf.load_centroids_from_json(path_json_moments)
    except Exception as e:
        print(f"Fehler beim Laden der JSON-Daten: {e}")
        import traceback
        traceback.print_exc()
        return []

    if len(contours_analys) != len(moments_data):
        print(f"Anzahl der Konturen ({len(contours_analys)}) ≠ Anzahl der Zentroide ({len(moments_data)})")
        return []

    try:
        # Lade auch die originalen JSON-Daten um IDs zu bekommen
        import json
        with open(path_json_moments, "r") as f:
            moments_json = json.load(f)
        
        # Überprüfe ob moments_json im alten Format ist (mit id, cx, cy, area)
        if moments_json and isinstance(moments_json[0], dict) and "cx" in moments_json[0]:
            # Altes Format - Daten sind korrekt
            pass
        else:
            # Neues Format mit Orientierungen - verwende die 'center' Daten
            moments_json = None
        
        for i, (contour, moment_coords) in enumerate(zip(contours_analys, moments_data)):
            # ✅ Korrekte Form: (N, 1, 2)
            contour = np.array(contour).reshape(-1, 1, 2)

            cx = int(moment_coords[0])
            cy = int(moment_coords[1])
            # Hole die ID aus den originalen JSON-Daten
            if moments_json and i < len(moments_json):
                block_id = moments_json[i]["id"]
            else:
                block_id = i

            # Berechne minimales umschließendes Rechteck
            rect = cv2.minAreaRect(contour)
            rect_w, rect_h = rect[1]
            angle = rect[2]

            # OpenCV 4.5.1+ : minAreaRect gibt angle in [0°, 90°)
            # angle ist relativ zur "width"-Kante, die NICHT zwingend die lange Seite ist.
            # Korrektur: Winkel soll die LANGE Achse des Blocks beschreiben.
            if rect_w < rect_h:
                # Width ist die kurze Seite → drehe 90° damit Winkel die lange Seite trackt
                corrected_angle = angle + 90.0
                width = rect_h   # Lange Seite
                height = rect_w  # Kurze Seite
            else:
                corrected_angle = angle
                width = rect_w
                height = rect_h
            # corrected_angle ∈ [0°, 180°) = Orientierung der langen Block-Achse im Bild
            # 0° = horizontal, 90° = vertikal

            # Hauptachsen-Vektor (im Bild-Koordinatensystem)
            angle_rad = np.radians(corrected_angle)
            main_axis_x = np.cos(angle_rad)
            main_axis_y = np.sin(angle_rad)

            results.append({
                'id': block_id,
                'center': (cx, cy),
                'angle': corrected_angle,
                'main_axis_x': float(main_axis_x),
                'main_axis_y': float(main_axis_y),
                'width': width,
                'height': height,
                'rotation_vector': [float(main_axis_x), float(main_axis_y)]
            })

    except Exception as e:
        print(f"Fehler bei der Berechnung der Orientierung: {e}")
        import traceback
        traceback.print_exc()
        return []

    return results

def update_json_with_blockdata(path_blockinfo, new_infos_block):
    """
    Speichert Orientierungsdaten in block_info.json (überschreibt existierende Daten).
    
    :param path_blockinfo: Pfad zur block_info.json Datei
    :param new_infos_block: Liste mit Orientierungsdaten von allen Blöcken
    """
    try:
        # Konvertiere NumPy-Datentypen zu Python-Datentypen für JSON-Serialisierung
        cleaned_data = []
        for block in new_infos_block:
            cleaned_block = {}
            for key, value in block.items():
                if isinstance(value, np.integer):
                    cleaned_block[key] = int(value)
                elif isinstance(value, np.floating):
                    cleaned_block[key] = float(value)
                elif isinstance(value, (list, tuple)):
                    cleaned_block[key] = [float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v for v in value]
                else:
                    cleaned_block[key] = value
            cleaned_data.append(cleaned_block)
        
        # Speichere die bereinigten Daten
        with open(path_blockinfo, "w") as f:
            json.dump(cleaned_data, f, indent=2)
        print(f"Blockdaten erfolgreich gespeichert: {len(cleaned_data)} Blöcke")
    except Exception as e:
        print(f"Fehler beim Speichern der Blockdaten: {e}")
        import traceback
        traceback.print_exc()
    

def load_data(path): 
    Data = []
    with open(path, "r") as f:
        Data = json.load(f)
    
    return Data