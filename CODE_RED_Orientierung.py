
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
def calculate_block_orientation_vektor(path_json_contours, path_json_moments):
    # Lade Konturen (Liste von np.arrays)
    contours = cdf.load_contours_from_json(path_json_contours)
    
    # Lade Zentroide (Liste von Dictionaries)
    moments_list = cdf.load_centroids_from_json(path_json_moments)
    
    results = []
    
    # Iteriere über alle Blöcke
    for i, moment in enumerate(moments_list):
        # Extrahiere Zentroid-Koordinaten aus dem Dictionary
        cx = moment["cx"]
        cy = moment["cy"]
        
        # Verwende die entsprechende Kontur (gleicher Index)
        contour = contours[i]
        
        # Berechne minimales umschließendes Rechteck
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        angle = rect[2]
        
        # Winkelkorrektur
        corrected_angle = 90 + angle if angle < -45 else angle
        
        # Hauptachsen-Vektor berechnen
        angle_rad = np.radians(corrected_angle)
        main_axis_x = np.cos(angle_rad)
        main_axis_y = np.sin(angle_rad)
        
        # Füge Ergebnis hinzu
        results.append({
            'id': moment["id"],  # ID aus den Zentroid-Daten
            'center': (cx, cy),
            'angle': corrected_angle,
            'main_axis_x': main_axis_x,
            'main_axis_y': main_axis_y,
            'width': width,
            'height': height,
            'rotation_vector': [main_axis_x, main_axis_y]
        })
    
    return results  # Liste aller berechneten Block-Orientierungen

def update_json_with_blockdata(path_blockinfo, new_infos_block):
    """
    Aktualisiert JSON-Daten mit Orientierungsdaten aus Contours.
    
    :param json_data: JSON-Daten (Dictionary oder String)
    :param contours: List mit Blockinfo
    :return: Aktualisierte JSON-Daten
    """
    try:    
        upadeted_Blockdata = new_infos_block

        with open(path_blockinfo, "w") as f:
            json.dump(upadeted_Blockdata, f, indent=2)
        print("Blockdaten wurden erfolgreich gespeichert")
    except Exception as e:
        print("Speichern der gesammten Blockdaten hat nicht geklappt")
    

def load_data(path): 
    Data = []
    with open(path, "r") as f:
        Data = json.load(f)
    
    return Data