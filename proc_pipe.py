import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import cv2
import os
import sys 
import json
import time



def img_processing(combined):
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
        MedBlur_Combined = cdf.MedianBlurr(BiBlur_Combined,5)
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
        edges = cdf.detect_edges(CLAHE_Combined, 40, 100)
        ChSum +=1 
        contours = cdf.find_contours(edges)
        ChSum +=1
        contours_analysis = cdf.analysze_contour(contours, min_area=1000)
        ChSum +=1
        cdf.save_contours(contours_analysis, path_contours)
        ChSum +=1
        contours_f_JSON = cdf.load_contours_from_json(path_contours)
        ChSum += 1
        momentencalc = cdf.calculate_centroids(contours_analysis)
        ChSum += 1
        cdf.save_centroids_to_json(momentencalc, path_blockdata)
        ChSum += 1
        rotation_data = cdo.calculate_block_orientation_vektor(contours)
        ChSum += 1
        cdo.update_json_with_blockdata(rotation_data)
        ChSum += 1

    except Exception as e:
        print(f"Break in der Bestimmung der Konturen oder der Momente an der Stelle: {ChSum} (1-4:con 5-7:mom 8/9: Ori )")

    
    '''
    Anzeige und Zeichnung der einzelnen zwischenstufen + Zeichenfunktionen
    Angezeit werden: 
    Filterstufen: RAW, Closed, Biliteral, Median, CLAH, Edges, Contours
    '''
    try:
        cv2.imshow("RAW", combined)
        cv2.imshow("Done Filter", MedBlur_Combined)
        cv2.imshow("Edges", edges)
    except Exception as e:
        print("Fehler in der Ausgabe von _RAW_, _Done_Filter_ oder _Edges_")
    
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
        cv2.imshwow("Bild mit Koordinaten", img_with_system)
    except Exception as e:
        print("Koordinatensysteme konnten nicht gezeichnet werden")

    

    '''
    Speichern und Rückgabe
    '''

    return img_with_system




