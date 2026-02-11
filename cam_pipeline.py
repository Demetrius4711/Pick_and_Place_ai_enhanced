import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import CODE_RED_PIPE as crp
import proc_pipe as pp
import block_gripper as bg
import coord_calc as cc
import cv2
import os
import sys 
import json
import time
import numpy as np



# Zeitgesteuerte Bildausgabe für die Filtereinstellung
def CamCall(S, filterdepth: tuple, enable_gripper=False, cobot_position=(0, 0, 0)):
    """
    Lädt ein Bild aus der Kamera für S Sekunden.
    Gibt das letzte kombinierte Bild zurück oder None bei Fehler.
    
    :param S: Dauer in Sekunden (z. B. 10)
    :param filterdepth: Tiefenbereich (min, max) in mm
    :param enable_gripper: Aktiviere automatisches Greifen (True/False)
    :param cobot_position: Aktuelle Cobot-Position (x, y, z)
    :return: kombiniertes Bild (np.array) oder None
    """
    pipeline, config = cdf.Cam_Config()
    align = cdf.create_align_objekt()
    x, y = filterdepth

    # Initialisiere Komponenten
    detection_pipeline = bg.BlockDetectionPipeline()
    gripper = None

    if enable_gripper:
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

        last_combined_image = None

        while time.time() < end_time:
            # Frames abrufen mit Multi-Frame Stacking für bessere Tiefenqualität
            # Stacking: 5 Frames mit 33ms Abstand → ~165ms Latenz, füllt transiente Löcher
            stacked_depth, color_frame = cdf.Input_Align_Stacked(align, pipeline, num_frames=5, wait_ms=33)

            # Prüfen, ob Frames gültig sind
            if stacked_depth is None or color_frame is None:
                print("Keine gültigen Frames erhalten, versuche erneut...")
                # Fallback: einzelner Frame
                depth_frame, color_frame = cdf.Input_Align(align, pipeline)
                if depth_frame is None or color_frame is None:
                    continue
                depth_image, color_image = cdf.Convert_Inp_To_NP(depth_frame, color_frame)
            else:
                # Stacking erfolgreich - konvertiere mit zusätzlichem Inpainting
                depth_image, color_image = cdf.Convert_Inp_To_NP(stacked_depth, color_frame, apply_filters=True)

            if depth_image is None or color_image is None:
                print("Konvertierung fehlgeschlagen")
                continue

            # Quick-quality check: prüfe ob depth eine valide Varianz aufweist
            try:
                valid_depths = depth_image[depth_image>0]
                if valid_depths.size > 0:
                    std = float(valid_depths.std())
                    mean_d = float(valid_depths.mean())
                    hole_pct = 100.0 * (depth_image == 0).sum() / depth_image.size
                    print(f"📏 Depth-Qualität: mean={mean_d:.0f}mm, std={std:.1f}mm, Löcher={hole_pct:.1f}%")
                else:
                    print("⚠️  Keine gültigen Tiefenpixel gefunden")
            except Exception:
                pass

            # Tiefenmaske erstellen
            depth_mask = cdf.Depth_filter(x, y, depth_image)
            
            # Auto-adjust Pipeline basierend auf Tiefendaten
            if detection_pipeline.is_adaptive:
                min_depth, max_depth = detection_pipeline.auto_adjust_depth_range(depth_image)
                detection_pipeline.set_depth_range(min_depth, max_depth)

            # Versuche Height-Map / Mask basierend auf geschätzter Tisch-Ebene zu erstellen
            height_mask = depth_mask
            try:
                plane = getattr(detection_pipeline, 'last_plane', None)
                if plane is not None:
                    hm = detection_pipeline.height_map_from_plane(depth_image, plane)
                    mask_from_plane = detection_pipeline.height_mask_from_plane(depth_image, plane, h_min=8, h_max=200)
                    # Fallback: wenn plane-basierte Maske zu wenige Pixel hat, verwende einfache Tiefenmaske
                    if mask_from_plane is not None:
                        nonzero = int((mask_from_plane > 0).sum())
                        print(f"Height-mask pixels: {nonzero}")
                        if nonzero > 500:  # arbitrary threshold
                            height_mask = mask_from_plane
                        else:
                            print("Height-mask zu klein, verwende Depth-range-Maske als Fallback")
                            # save debug images
                            try:
                                import os
                                debug_dir = "/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/debug"
                                os.makedirs(debug_dir, exist_ok=True)
                                cv2.imwrite(os.path.join(debug_dir, "depth_mask_fallback.png"), (depth_mask.astype('uint8')*255))
                                if hm is not None:
                                    hm_vis = np.nan_to_num(hm, nan=0.0)
                                    hm_norm = cv2.normalize(hm_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                                    cv2.imwrite(os.path.join(debug_dir, "height_map.png"), hm_norm)
                            except Exception:
                                pass
            except Exception as e:
                print(f"Warnung: Height-mask konnte nicht erzeugt werden: {e}")

            # Verarbeite mit voller Filterung, wende Maske am Ende an
            pp.img_processing(color_image=color_image, depth_image=depth_image, depth_mask=height_mask)

            # Lade erkannte Blöcke aus block_info.json
            try:
                with open("/home/cobot-2/Desktop/PR3/Pick-and-Place/STORAGE/block_info.json", "r") as f:
                    block_data = json.load(f)
                
                if block_data and len(block_data) > 0:
                    # Greife den ersten Block
                    block = block_data[0]
                    
                    print(f"\n✓ Block erkannt: ID={block['id']}, Center={block['center']}, Angle={block['angle']:.1f}°")
                    
                    # Greife Block wenn aktiviert
                    if enable_gripper:
                        print(f"🎯 Greife Block {block['id']}...")

                        # Hole Center-Koordinaten
                        center = block['center']
                        if isinstance(center, (list, tuple)):
                            pixel_x, pixel_y = float(center[0]), float(center[1])
                        else:
                            pixel_x, pixel_y = center, center

                        # Hole Tiefenwert am Block-Mittelpunkt
                        try:
                            block_depth = int(depth_image[int(pixel_y), int(pixel_x)])
                        except:
                            block_depth = int((x + y) / 2)

                            # Greife Block wenn Greifer verbunden ist
                        if gripper and gripper.arm:
                            success = gripper.grasp_block(
                                block_center_x=pixel_x,
                                block_center_y=pixel_y,
                                block_depth_mm=block_depth,
                                cobot_x=cobot_position[0],
                                cobot_y=cobot_position[1],
                                cobot_z=cobot_position[2],
                                lift_height=100
                            )

                            if success:
                                print("✓ Block erfolgreich gegriffen!")
                                gripper.move_to_safe_position()
                            else:
                                print("✗ Greif-Operation fehlgeschlagen")
                        else:
                            print("⚠️  Greifer nicht initialisiert oder nicht verbunden")
                            
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"Fehler beim Greifen: {e}")

            # Prüfen auf Beenden
            if cdf.Exit_Fkt():
                print("Benutzerabbruch")
                break

        # Pipeline stoppen (nur wenn echte Pipeline gestartet wurde)
        if pipeline is not None:
            cdf.stop_pipeline(pipeline)
            print("Pipeline gestoppt")
        else:
            print("Simulation beendet")

        # Gripper trennen
        if gripper and gripper.arm:
            gripper.disconnect()

        # Rückgabe
        return last_combined_image if last_combined_image is not None else None

    except KeyboardInterrupt:
        print("Programm durch Benutzerabbruch beendet")
        if pipeline is not None:
            cdf.stop_pipeline(pipeline)
        return None
    except Exception as e:
        print(f"Unerwarteter Fehler: {str(e)}")
        if pipeline is not None:
            cdf.stop_pipeline(pipeline)
        return None
