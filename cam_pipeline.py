import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import CODE_RED_PIPE as crp
import proc_pipe as pp
import block_gripper as bg
import cv2
import os
import sys 
import json
import time
import numpy as np



# Zeitgesteuerte Bildausgabe für die Filtereinstellung
def CamCall(S, filterdepth: tuple, enable_gripper=False, cobot_position=(0, 0, 0), gripper_instance=None):
    """
    Lädt ein Bild aus der Kamera für S Sekunden.
    Gibt das letzte kombinierte Bild zurück oder None bei Fehler.
    
    :param S: Dauer in Sekunden (z. B. 10)
    :param filterdepth: Tiefenbereich (min, max) in mm
    :param enable_gripper: Aktiviere automatisches Greifen (True/False)
    :param cobot_position: Aktuelle Cobot-Position (x, y, z)
    :param gripper_instance: Bereits initialisierte Gripper-Instanz (optional)
    :return: kombiniertes Bild (np.array) oder None
    """
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    x, y = filterdepth

    # Verwende übergebene Gripper-Instanz oder erstelle neue
    gripper = None
    if enable_gripper:
        if gripper_instance is not None and gripper_instance.arm is not None:
            gripper = gripper_instance
            print("🤖 Verwende bestehende Gripper-Verbindung")
        else:
            print("🤖 Initialisiere XArm Gripper...")
            gripper = bg.XArmBlockGripper(enable_auto_connect=True)
            if gripper.arm is None:
                print("⚠️  Gripper nicht erreichbar - nur Erkennung aktiv")
                gripper = None

    try:
        profile = cdf.start_pipeline(pipeline, config)
        if profile is None:
            print("Fehler: Pipeline konnte nicht gestartet werden")
            return None

        print(f"Kamera läuft für {S} Sekunden...")
        if enable_gripper:
            print("🤖 Greifen aktiviert - erkannte Blöcke werden automatisch gegriffen")

        start_time = time.time()
        end_time = start_time + S

        last_combined_image = None  # Speichere letztes Bild

        while time.time() < end_time:
            # Frames abrufen (original funktionierende Methode)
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

            # Tiefenmaske erstellen
            depth_mask = cdf.Depth_filter(x, y, depth_image)

            # Kombiniertes Bild erstellen (für Anzeige)
            combined_image = cdf.combine_image(depth_mask, color_image, depth_image)

            if combined_image is not None:
                last_combined_image = combined_image
            else:
                print("Fehler beim Kombinieren der Bilder")

            # Prüfen auf Beenden (z. B. 'q' drücken)
            if cdf.Exit_Fkt():
                print("Benutzerabbruch")
                break

            # Bildverarbeitung + Greifen — alles in proc_pipe
            pp.img_processing(
                color_image=color_image,
                depth_image=depth_image,
                depth_mask=depth_mask,
                enable_gripper=enable_gripper,
                gripper=gripper,
                cobot_position=cobot_position
            )

        # Pipeline stoppen
        cdf.stop_pipeline(pipeline)
        print("Pipeline gestoppt")

        # Gripper trennen (nur wenn wir ihn selbst erstellt haben)
        if gripper and gripper.arm and gripper_instance is None:
            gripper.disconnect()

        # Rückgabe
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
