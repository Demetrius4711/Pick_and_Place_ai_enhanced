import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import proc_pipe as pp
import cv2
import os
import sys 
import json
import time

'''

OpenCV erkennt die Orientierung der Blöcke im Kamerabild
Layer Image as basis

check duplicate json save / dump
'''

def Processing_pipeline(combined):
    if combined is None:
        return None
    
    # Speichere das Originalbild
    original_img = combined.copy()
    
    """
    aktueller Stack => BiBlur + Median + Grauß = Into => Edgetetection -> Contouren -> 

    neuer Stack => BiBlur + Median + Gauß + CLAH -> Canny 
    """
    
    cv2.imshow('Natural', combined)

    # schließen der Black Spots
    Closed_Combinde = cdf.FillBlack(combined)
    cv2.imshow('Black Sports filled', Closed_Combinde)

    # 1. Blur anwenden
    Blur_combined_0 = cdf.BiBlur_Fkt(Closed_Combinde)
    cv2.imshow('Nach Biliteral Blur 1', Blur_combined_0)
    
    # Median Blur
    Blur_combined_1 = cdf.MedianBlurr(Blur_combined_0, 5)
    cv2.imshow('Nach BiBlur und Median', Blur_combined_1)

    # CLAH Filter
    CLAH_combined_3 = cdf.CLAHE_Filter(Blur_combined_1)
    cv2.imshow('Nach CLAH', CLAH_combined_3)

    # 2. Kantenerkennung
    edges = cdf.detect_edges(CLAH_combined_3, 40, 100)
    cv2.imshow('Kanten 3', edges)
    
    # 3. Konturen finden
    contours = cdf.find_contours(edges)
    
    # 4. Konturen filtern
    analy_con = cdf.analysze_contour(contours, min_area=1000)
    
    # 5. Konturen auf dem Originalbild zeichnen
    if len(analy_con) > 0:
        contour_img = original_img.copy()
        cv2.drawContours(contour_img, analy_con, -1, (0, 255, 0), 2)
        print(f"Gefundene Konturen: {len(analy_con)}")
        cdf.save_contours(contours)
    else:
        contour_img = original_img.copy()
        cv2.imshow('Konturen', combined)
        print("Keine Konturen gefunden")

    # 6. Zeichnen der Punkte auf das Bild 
    contours_fr_Json = cdf.load_contours_from_json()
    momentencalc = cdf.calculate_centroids(contours_fr_Json)
    cdf.save_centroids_to_json(momentencalc)

    img_with_points = cdf.draw_centroids(contour_img, momentencalc)
    
    # 7. **NEU: Koordinatensystem und Orientierung einzeichnen**
    oriented_img = img_with_points.copy()
    block_orientations = []
    
    if len(analy_con) > 0:
        print("Berechne und zeichne Koordinatensysteme für gefundene Blöcke...")
        for i, contour in enumerate(analy_con):
            try:
                # Berechne Orientierung
                orientation = cdo.calculate_block_orientation(contour)
                rotation_data = cdo.calculate_block_rotation_vector(contour)
                
                # Speichere Orientierungsdaten
                block_info = {
                    'block_id': i,
                    'orientation': orientation,
                    'rotation_data': rotation_data
                }
                block_orientations.append(block_info)
                
                # Zeichne Koordinatensystem
                center = rotation_data['center']
                angle = rotation_data['angle']
                main_axis_x = rotation_data['main_axis_x']
                main_axis_y = rotation_data['main_axis_y']
                
                # Koordinatensystem-Länge
                length = 40
                
                # Zeichne X-Achse (rot) - positive X-Richtung
                x_end_x = int(center[0] + main_axis_x * length)
                x_end_y = int(center[1] + main_axis_y * length)
                cv2.arrowedLine(oriented_img, 
                              (int(center[0]), int(center[1])), 
                              (x_end_x, x_end_y), 
                              (0, 0, 255),  # Rot für X-Achse
                              2, 
                              cv2.LINE_AA, 
                              0, 
                              0.3)
                
                # Zeichne Y-Achse (blau) - positive Y-Richtung
                # Berechne senkrechte Richtung (90° gegen den Uhrzeigersinn)
                y_axis_x = -main_axis_y  # Senkrechte Richtung
                y_axis_y = main_axis_x   # Senkrechte Richtung
                
                y_end_x = int(center[0] + y_axis_x * length)
                y_end_y = int(center[1] + y_axis_y * length)
                cv2.arrowedLine(oriented_img, 
                              (int(center[0]), int(center[1])), 
                              (y_end_x, y_end_y), 
                              (255, 0, 0),  # Blau für Y-Achse
                              2, 
                              cv2.LINE_AA, 
                              0, 
                              0.3)
                
                # Zeichne Winkel-Text
                text_pos = (int(center[0]) + 10, int(center[1]) - 10)
                cv2.putText(oriented_img, 
                           f"{orientation:.1f}°", 
                           text_pos, 
                           cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, 
                           (255, 255, 0),  # Gelb für Text
                           1, 
                           cv2.LINE_AA)
                
                print(f"Block {i}: Orientation = {orientation:.2f}°")
                
            except Exception as e:
                print(f"Fehler bei Berechnung für Block {i}: {e}")
                continue
    
    # 8. **Zeige das Bild mit Koordinatensystemen**
    cv2.imshow('Momente mit Koordinatensystemen', oriented_img)
    
    # 9. **Speichere Orientierungsdaten in JSON**
    if block_orientations:
        # Erstelle JSON-Struktur mit Orientierungsdaten
        orientation_data = {
            'blocks': block_orientations,
            'timestamp': time.time()
        }
        
        # Speichere in Datei
        try:
            with open('block_orientations.json', 'w') as f:
                json.dump(orientation_data, f, indent=2)
            print("Orientierungsdaten gespeichert in 'block_orientations.json'")
        except Exception as e:
            print(f"Fehler beim Speichern der Orientierungsdaten: {e}")
    
    # **WICHTIG: Nur das Bild zurückgeben, nicht das Tupel**
    return oriented_img  # Nur das Bild zurückgeben






#--------------------------------------------------------------------------

def CamPipeline():
    # Init und config Realsense
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()


    try: 
        profile = cdf.start_pipeline(pipeline, config)
        if profile is None:
            print("Fehler: Pipeline konnte nicht gestartet werden")
            return

        print("Drücken Sie 'q' zum Beenden")
        
        while True: 
            # Frames abrufen
            depth_frame, color_frame = cdf.Input_Align(align, pipeline)
            
            # Prüfen, ob Frames gültig sind
            if depth_frame is None or color_frame is None:
                print("Keine gültigen Frames erhalten, versuche erneut...")
                continue
                
            # Frames in Numpy Arrays konvertieren
            depth_image, color_image = cdf.Convert_Inp_To_NP(depth_frame, color_frame)
            
            if depth_image is None or color_image is None:
                print("Konvertierung fehlgeschlagen")
                continue

            # Tiefenmaske erstellen (600-700 mm für Suchbereich)
            depth_mask = cdf.Depth_filter(600, 700, depth_image)

            # Kombiniertes Bild erstellen
            combined_image = cdf.combine_image(depth_mask, color_image, depth_image)
            
            if combined_image is not None:
                # Anzeigen des kombinierten Bildes
                #cdf.show_img(combined_image)
                
                # Verarbeitungspipeline aufrufen
                processedImg = pp.img_processing(combined_image)
                
                # Optional: Verarbeitungsergebnisse anzeigen
                if processedImg is not None:
                    print(f"Gefundene Konturen: {len(processedImg)}")
            else:
                print("Fehler beim Kombinieren der Bilder")
            
            # Prüfen auf Beenden
            if cdf.Exit_Fkt():
                break
            
    except KeyboardInterrupt:
        print("Programm durch Benutzerabbruch beendet")
    except Exception as e:
        print(f"Unerwarteter Fehler: {str(e)}")
        exc_type, exc_obj, exc_tb = sys.exc_info()
        fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
        print(exc_type, fname, exc_tb.tb_lineno)
    finally:     
        cdf.stop_pipeline(pipeline)
        print("Pipeline gestoppt")

      
def SingleFrameProcessing(img):
    if img is None:
        print("Das Bild konnte nicht geladen werden")
        return
    
    # Verarbeite das Bild
    processed_img = pp.img_processing(img)
    
    # Zeige das verarbeitete Bild an
    cv2.imshow("Verarbeitetes Bild", processed_img)
    
    # Warte auf eine beliebige Taste, um das Fenster zu schließen
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Zeitgesteuerte Bildausgabe für die Filtereinstellung
def CamCall(S):
    """
    Lädt ein Bild aus der Kamera für S Sekunden.
    Gibt das letzte kombinierte Bild zurück oder None bei Fehler.
    
    :param S: Dauer in Sekunden (z. B. 10)
    :return: kombiniertes Bild (np.array) oder None
    """
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()

    try:
        profile = cdf.start_pipeline(pipeline, config)
        if profile is None:
            print("Fehler: Pipeline konnte nicht gestartet werden")
            return None

        print(f"Kamera läuft für {S} Sekunden...")

        start_time = time.time()
        end_time = start_time + S

        last_combined_image = None  # Speichere letztes Bild

        while time.time() < end_time:
            # Frames abrufen
            depth_frame, color_frame = cdf.Input_Align(align, pipeline)

            # Prüfen, ob Frames gültig sind
            if depth_frame is None or color_frame is None:
                print("Keine gültigen Frames erhalten, versuche erneut...")
                continue
            time.sleep(1)

            # Frames in Numpy Arrays konvertieren
            depth_image, color_image = cdf.Convert_Inp_To_NP(depth_frame, color_frame)

            if depth_image is None or color_image is None:
                print("Konvertierung fehlgeschlagen")
                continue

            # Tiefenmaske erstellen (600-700 mm für Suchbereich)
            depth_mask = cdf.Depth_filter(600, 700, depth_image)

            # Kombiniertes Bild erstellen
            combined_image = cdf.combine_image(depth_mask, color_image, depth_image)

            if combined_image is not None:
                last_combined_image = combined_image  # Aktualisiere letztes Bild
            else:
                print("Fehler beim Kombinieren der Bilder")

            # Prüfen auf Beenden (z. B. 'q' drücken)
            if cdf.Exit_Fkt():
                print("Benutzerabbruch")
                break

        # Pipeline stoppen
        cdf.stop_pipeline(pipeline)
        print("Pipeline gestoppt")

        # Rückgabe: letztes gültiges Bild oder None
        if last_combined_image is not None:
            print(f"Bild erfolgreich erfasst nach {S} Sekunden")
            return last_combined_image
        else:
            print("Kein gültiges Bild erfasst")
            return None

    except KeyboardInterrupt:
        print("Programm durch Benutzerabbruch beendet")
        cdf.stop_pipeline(pipeline)
        return None
    except Exception as e:
        print(f"Unerwarteter Fehler: {str(e)}")
        cdf.stop_pipeline(pipeline)
        return None


# Funktion zum Abrufen eines Bildes für Kalibrierung
def getPictureforCalibrate():
    """
    Gibt ein Bild für die Kalibrierung zurück:
    - Zuerst versucht sie, ein Bild von der Kamera zu holen (10 Sekunden)
    - Falls das fehlschlägt, wird ein einzelnes Bild aus dem Ordner geladen.
    """
    print("Versuche, ein Bild von der Kamera zu laden...")

    # Versuche, ein Bild aus der Kamera zu holen (10 Sekunden)
    image = CamCall(S=10)

    if image is not None:
        print("Bild erfolgreich von der Kamera geladen")
        return image

    # Wenn Kamera fehlschlägt: Lade ein einzelnes Bild
    print("Kamera fehlgeschlagen. Lade Bild aus Ordner...")
    image = cdf.Single_Frame_input()

    if image is not None:
        print("Bild erfolgreich aus Ordner geladen")
        return image
    else:
        print("Kein Bild geladen – Fehler!")
        return None
