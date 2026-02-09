import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import CODE_RED_PIPE as crp
import proc_pipe as pp
import cv2
import os
import sys 
import json
import time



# Zeitgesteuerte Bildausgabe für die Filtereinstellung
def CamCall(S, filterdepth: tuple):
    """
    Lädt ein Bild aus der Kamera für S Sekunden.
    Gibt das letzte kombinierte Bild zurück oder None bei Fehler.
    
    :param S: Dauer in Sekunden (z. B. 10)
    :return: kombiniertes Bild (np.array) oder None
    """
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    x,y = filterdepth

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
            depth_mask = cdf.Depth_filter(x , y, depth_image)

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

            pp.img_processing(combined=combined_image)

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
