import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import cv2
import os
import sys 
import json
import time
import numpy as np



def img_processing(color_image, depth_image=None, depth_mask=None):
    """
    Verarbeitet das Bild: Filter → Kantendetection → Konturen → Orientierung
    Tiefenmaske wird am Ende angewendet um das Sichtfeld einzuschränken
    
    :param color_image: Farbbild
    :param depth_image: Tiefenbild (optional, für Anzeige)
    :param depth_mask: Tiefenmaske (optional, wird am Ende auf Konturen angewendet)
    """
    # Verwende color_image statt combined für Klarheit
    combined = color_image
    
    #Check if input is empty
    if combined is None:
        return None, print("Combined is None")
    
    #save original
    original_combined = combined.copy()

    #Implementierung der Automatischen Filteroptimierung
    
    '''
    durchlaufen der einzelnen Filter 
    FillBlack->BiliteralBlur->Median-Blur->CLAH-Filter
    Error sys: Checksum pro Filter +1 
    TODO: Filterreinfolge optimieren
    '''
    ChSum = 0

    try:
        Close_Combinde = cdf.FillBlack(combined)
        ChSum += 1
        BiBlur_Combined = cdf.BiBlur_Fkt(Close_Combinde)
        ChSum += 1
        # Leichteres Median-Blur für Kantenerhalt
        MedBlur_Combined = cdf.MedianBlurr(BiBlur_Combined, 3)
        ChSum += 1
        CLAHE_Combined = cdf.CLAHE_Filter(MedBlur_Combined)
        ChSum += 1
        print('Filtering worked')
    except Exception as e:
        print(f'Break in den Filtern an der Stelle {ChSum}: {e}')

    '''
    Kantenerkennung und Momentenberechnung mit der Orientierung + Speichern

    '''
    ChSum = 0
    block_orientation = []
    path_contours = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/save_contours.json"
    path_blockdata = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/block_info.json"
    try: 
        # Adaptive Canny-Schwellen basierend auf Median-Grauwert
        gray_for_canny = cv2.cvtColor(CLAHE_Combined, cv2.COLOR_BGR2GRAY) if len(CLAHE_Combined.shape) == 3 else CLAHE_Combined
        v = np.median(gray_for_canny)
        sigma = 0.5
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        # Falls Werte zu eng sind, setze Fallback mit aggressiveren Schwellen
        if upper - lower < 25:
            lower, upper = 25, 120
        edges = cdf.detect_edges(CLAHE_Combined, lower, upper)
        ChSum +=1 
        contours = cdf.find_contours(edges)
        ChSum +=1
        contours_analysis = cdf.analysze_contour(contours, min_area=1000)
        ChSum +=1
        
        # NEUE LOGIK: Tiefenmaske am Ende anwenden um Konturen zu filtern
        if depth_mask is not None:
            # Robustere Prüfung: nicht nur Schwerpunkt, sondern tatsächliche Überlappung
            filtered_contours = []
            # Normiere die Tiefenmaske auf uint8 (0/255)
            if depth_mask.dtype == bool:
                mask_u8 = (depth_mask.astype(np.uint8) * 255)
            else:
                mask_u8 = (depth_mask.astype(np.uint8))

            for contour in contours_analysis:
                # Erstelle eine Maske für die Kontur und prüfe Überlappung
                contour_mask = np.zeros(mask_u8.shape, dtype=np.uint8)
                cv2.drawContours(contour_mask, [contour], -1, 255, -1)
                overlap = cv2.bitwise_and(contour_mask, mask_u8)
                if cv2.countNonZero(overlap) > 50:  # wenn mehr als 50 Pixel überlappen
                    filtered_contours.append(contour)

            contours_analysis = filtered_contours
            print(f"Nach Tiefenmaske (Überlappung): {len(contours_analysis)} Konturen verbleibend")
        
        cdf.save_contours(contours_analysis, path_contours)
        ChSum +=1
        #contours_f_JSON = cdf.load_contours_from_json(path_contours)
        ChSum += 1
        momentencalc = cdf.calculate_centroids(contours_analysis)
        ChSum += 1
        cdf.save_centroids_to_json(momentencalc, path_blockdata)
        ChSum += 1
        rotation_data = cdo.calculate_block_orientation_vektor(contours_analysis, path_blockdata)
        ChSum += 1
        cdo.update_json_with_blockdata(path_blockdata, rotation_data)
        ChSum += 1

    except Exception as e:
        print(f"Break in der Bestimmung der Konturen oder der Momente an der Stelle: {ChSum} (1-4:con 5-7:mom 8/9: Ori )")
        print(f"Exception: {e}")
        import traceback
        traceback.print_exc()

    
    '''
    Anzeige und Zeichnung der einzelnen zwischenstufen + Zeichenfunktionen
    Angezeit werden: 
    Filterstufen: RAW, Closed, Biliteral, Median, CLAH, Edges, Contours
    '''
    try:
        cv2.imshow("RAW", combined)
        cv2.imshow("Done Filter", MedBlur_Combined)
        cv2.imshow("Edges", edges)
        
        # Zeige Tiefenmaske wenn vorhanden
        if depth_mask is not None:
            # Konvertiere zu uint8 für Anzeige (0-255)
            mask_display = (depth_mask.astype(np.float32) / depth_mask.max() * 255).astype(np.uint8) if depth_mask.max() > 0 else depth_mask.astype(np.uint8)
            cv2.imshow("Tiefenmaske", mask_display)
            
    except Exception as e:
        print("Fehler in der Ausgabe von _RAW_, _Done_Filter_, _Edges_ oder _Tiefenmaske_")
    
    try:
        if len(contours_analysis) > 0:
            contour_img = combined.copy()
            cv2.drawContours(contour_img, contours_analysis, -1, (0, 255, 0), 2)
            print(f"Gefundene Konturen: {len(contours_analysis)}")
            cdf.save_contours(contours)
        else:
            contour_img = combined.copy()
            cv2.imshow('Konturen', combined)
            print("Keine Konturen gefunden")
    except Exception as e:
        print("in der konturenanzeige ist was schiefgelaufen")
    
    try:
        img_with_points = cdf.draw_centroids(contour_img, momentencalc)
        cv2.imshow("img mit Mittelpunkten", img_with_points)
    except Exception as e:
        print("in der Momentendarstellung ist was schiefgelaufen")

    try:
        img_with_system = cdf.draw_coordinate_system_to_moments(img_with_points, path_blockdata, path_contours)
        cv2.imshow("Bild mit Koordinaten", img_with_system)
    except Exception as e:
        print("Koordinatensysteme konnten nicht gezeichnet werden")

    

    '''
    Speichern und Rückgabe
    '''

    return img_with_system




