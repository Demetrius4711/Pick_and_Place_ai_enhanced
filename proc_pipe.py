import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
import cv2
import os
import sys 
import json
import time
import numpy as np
import csv
from typing import Tuple, Dict



def img_processing(color_image, depth_image=None, depth_mask=None, enable_gripper=False, gripper=None, cobot_position=(0, 0, 0)):
    """
    Verarbeitet das Bild: Filter → Kantendetection → Konturen → Orientierung → Greifen
    Tiefenmaske wird VOR der Kantendetection als Vorfilter angewendet,
    sodass nur Bereiche mit gültiger Objekthöhe verarbeitet werden.
    
    :param color_image: Farbbild
    :param depth_image: Tiefenbild (optional, für Tiefenkanten)
    :param depth_mask: Tiefenmaske (optional, wird als Vorfilter auf Farbbild angewendet)
    :param enable_gripper: Aktiviere automatisches Greifen (True/False)
    :param gripper: XArmBlockGripper-Instanz (optional)
    :param cobot_position: Aktuelle Cobot-Position (x, y, z)
    """
    # Verwende color_image statt combined für Klarheit
    combined = color_image
    
    #Check if input is empty
    if combined is None:
        return None, print("Combined is None")
    
    #save original
    original_combined = combined.copy()

    # ===== DEPTH-MASKE ALS VORFILTER =====
    # Maske auf Farbbild anwenden BEVOR Filter und Kantendetection laufen
    # Nur Bereiche mit gültiger Objekthöhe bleiben erhalten
    if depth_mask is not None:
        if depth_mask.dtype == bool:
            mask_pre = depth_mask.astype(np.uint8) * 255
        else:
            mask_pre = depth_mask.astype(np.uint8)
        
        # Maske leicht dilatieren um Randpixel der Objekte nicht abzuschneiden
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask_pre = cv2.dilate(mask_pre, dilate_kernel, iterations=2)
        
        # Farbbild maskieren: Bereiche ohne Objekthöhe werden schwarz
        combined = cv2.bitwise_and(combined, combined, mask=mask_pre)
        print(f"  Depth-Vorfilter: {np.count_nonzero(mask_pre)}/{mask_pre.size} Pixel aktiv ({100.0*np.count_nonzero(mask_pre)/mask_pre.size:.1f}%)")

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
        # Canny-Schwellen: niedrigere Werte für bessere Block-Erkennung
        gray_for_canny = cv2.cvtColor(CLAHE_Combined, cv2.COLOR_BGR2GRAY) if len(CLAHE_Combined.shape) == 3 else CLAHE_Combined
        
        # Feste niedrige Schwellen für robuste Kantenerkennung
        lower, upper = 25, 75
        edges = cdf.detect_edges(CLAHE_Combined, lower, upper)
        
        # Morphologisches CLOSE um gebrochene Kanten zu verbinden und Rauschen zu glätten
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, morph_kernel)
        # Dilate+Erode um nahe Kanten zu verbinden (schließt kleine Lücken)
        edges = cv2.dilate(edges, morph_kernel, iterations=1)
        edges = cv2.erode(edges, morph_kernel, iterations=1)
        ChSum +=1 

        # Depth-edge integration (combine color edges with strong depth gradients)
        # ONLY apply if depth image has good coverage (>50% valid pixels)
        depth_edges_vis = None
        try:
            if depth_image is not None:
                valid_depth_pct = 100.0 * np.count_nonzero(depth_image) / depth_image.size
                if valid_depth_pct > 50.0:
                    d = depth_image.astype('float32')
                    d[depth_image == 0] = np.nan
                    lap = cv2.Laplacian(d, cv2.CV_32F)
                    lap_abs = np.abs(lap)
                    valid_lap = lap_abs[~np.isnan(lap_abs) & (lap_abs > 0)]
                    if valid_lap.size > 0:
                        thr = min(500.0, np.percentile(valid_lap, 85))
                    else:
                        thr = 50.0
                    depth_edges = (lap_abs >= max(10.0, thr * 0.3)).astype('uint8') * 255
                    depth_edges = np.nan_to_num(depth_edges, nan=0).astype('uint8')
                    depth_edges_vis = depth_edges
                    
                    edges = cv2.bitwise_or(edges, depth_edges)
                    print(f"  Depth-edge integration: {valid_depth_pct:.1f}% valid, thr={thr:.1f}, added {np.count_nonzero(depth_edges)} depth-edge pixels")
                else:
                    print(f"  Depth-edge skipped: nur {valid_depth_pct:.1f}% gültige Pixel")
        except Exception as e:
            print(f"  Depth-edge Fehler: {e}")

        contours = cdf.find_contours(edges)
        ChSum +=1

        # Save debug images
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
        os.makedirs(results_dir, exist_ok=True)
        try:
            edges_vis = (edges.astype(np.uint8))
            cv2.imwrite(os.path.join(results_dir, 'edges_debug.png'), edges_vis)
            if depth_edges_vis is not None:
                cv2.imwrite(os.path.join(results_dir, 'depth_edges_debug.png'), depth_edges_vis)
            pre_contour_img = combined.copy()
            cv2.drawContours(pre_contour_img, contours, -1, (255,0,0), 1)
            cv2.imwrite(os.path.join(results_dir, 'contours_pre_filter.png'), pre_contour_img)
        except Exception:
            pass

        contours_analysis = cdf.analysze_contour(contours, min_area=400, min_solidity=0.55, min_extent=0.35, aspect_ratio_range=(0.3,3.5), allow_vertices=None, length_ratio_range=(1.0,3.5), min_saturation=20, color_image=CLAHE_Combined)
        ChSum +=1
        
        # Tiefenmaske am Ende anwenden um Konturen zu filtern
        if depth_mask is not None:
            if depth_mask.dtype == bool:
                mask_u8 = (depth_mask.astype(np.uint8) * 255)
            else:
                mask_u8 = (depth_mask.astype(np.uint8))

            def score_contour(c, depth_img, mask_u8):
                feat = {}
                area = int(cv2.contourArea(c))
                feat['area'] = area
                hull = cv2.convexHull(c)
                hull_area = int(cv2.contourArea(hull)) if hull is not None else 0
                feat['hull_area'] = hull_area
                feat['solidity'] = float(area) / hull_area if hull_area > 0 else 0.0
                x, y, w, h = cv2.boundingRect(c)
                feat['extent'] = float(area) / max(1, w * h)
                feat['aspect'] = float(w) / float(h) if h > 0 else 0.0

                contour_mask = np.zeros(mask_u8.shape, dtype=np.uint8)
                cv2.drawContours(contour_mask, [c], -1, 255, -1)
                if depth_img is not None:
                    depths = depth_img[contour_mask == 255]
                    if depths.size > 0:
                        feat['depth_mean'] = float(np.mean(depths))
                        feat['depth_std'] = float(np.std(depths))
                    else:
                        feat['depth_mean'] = 0.0
                        feat['depth_std'] = 9999.0
                else:
                    feat['depth_mean'] = 0.0
                    feat['depth_std'] = 9999.0

                overlap = cv2.bitwise_and(contour_mask, mask_u8)
                feat['overlap_pixels'] = int(cv2.countNonZero(overlap))
                feat['overlap_ratio'] = float(feat['overlap_pixels']) / float(max(1, area))

                try:
                    from coord_calc import CoordinateConverter
                    calib = CoordinateConverter().calibration
                    feat['est_w_mm'] = (float(w) * feat['depth_mean']) / calib.fx if feat['depth_mean']>0 else 0.0
                    feat['est_h_mm'] = (float(h) * feat['depth_mean']) / calib.fy if feat['depth_mean']>0 else 0.0
                except Exception:
                    feat['est_w_mm'] = 0.0
                    feat['est_h_mm'] = 0.0

                a_norm = min(1.0, area / 20000.0)
                s = feat['solidity']
                e = feat['extent']
                aspect_score = 1.0 if 0.6 <= feat['aspect'] <= 1.5 else max(0.0, 1.0 - abs(feat['aspect'] - 1.0) / 2.0)
                depth_consistency = np.exp(-feat['depth_std'] / 50.0) if feat['depth_std'] < 9998 else 0.5
                overlap_score = 1.0 if feat['overlap_pixels'] >= 200 and feat['overlap_ratio'] >= 0.30 else 0.0

                score = (0.28 * a_norm) + (0.23 * s) + (0.14 * e) + (0.10 * aspect_score) + (0.10 * depth_consistency) + (0.10 * overlap_score) + (0.05 * min(1.0, feat['est_w_mm']/100.0))
                feat['score'] = float(score)

                results_dir_local = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
                cfg_path = os.path.join(results_dir_local, 'filters_config.json')
                min_w, max_w, min_h, max_h = 10.0, 500.0, 10.0, 500.0
                try:
                    if os.path.exists(cfg_path):
                        with open(cfg_path, 'r') as f:
                            cfg = json.load(f)
                        min_w = float(cfg.get('min_width_mm', min_w))
                        max_w = float(cfg.get('max_width_mm', max_w))
                        min_h = float(cfg.get('min_height_mm', min_h))
                        max_h = float(cfg.get('max_height_mm', max_h))
                except Exception:
                    pass

                if (feat['est_w_mm'] > 0 and (feat['est_w_mm'] < min_w or feat['est_w_mm'] > max_w)) or \
                   (feat['est_h_mm'] > 0 and (feat['est_h_mm'] < min_h or feat['est_h_mm'] > max_h)):
                    feat['accepted'] = False
                    feat['score'] = float(min(feat['score'], 0.5))
                else:
                    feat['accepted'] = feat['score'] >= 0.65

                return feat

            scored = []
            for idx, contour in enumerate(contours_analysis):
                feats = score_contour(contour, depth_image, mask_u8)
                feats['id'] = idx
                scored.append((contour, feats))

            filtered_contours = [c for c, f in scored if f['accepted']]

            results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
            os.makedirs(results_dir, exist_ok=True)
            csv_path = os.path.join(results_dir, 'detection_scores.csv')
            overlay = combined.copy()
            with open(csv_path, 'w', newline='') as csvfile:
                fieldnames = ['id','area','solidity','extent','aspect','depth_mean','depth_std','overlap_pixels','overlap_ratio','est_w_mm','est_h_mm','score','accepted']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for c, f in scored:
                    row = {k: f.get(k, '') for k in fieldnames}
                    writer.writerow(row)
                    M = cv2.moments(c)
                    if M.get('m00',0) != 0:
                        cx = int(M['m10']/M['m00'])
                        cy = int(M['m01']/M['m00'])
                    else:
                        cx, cy = 0, 0
                    color = (0,255,0) if f['accepted'] else (0,0,255)
                    cv2.drawContours(overlay, [c], -1, color, 2)
                    text = f"{f['score']:.2f} {int(f.get('est_w_mm',0))}mm"
                    cv2.putText(overlay, text, (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.imwrite(os.path.join(results_dir, 'detection_scores.png'), overlay)

            contours_analysis = filtered_contours
            print(f"Nach Tiefenmaske+Scoring: {len(contours_analysis)} Konturen verbleibend")
        
        cdf.save_contours(contours_analysis, path_contours)
        ChSum +=1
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
    Anzeige: Ein kombiniertes Debug-Fenster (2x2 Grid)
    Oben links:  Original + erkannte Konturen (grün) + Block-IDs
    Oben rechts: Kantenbild (Edges)
    Unten links: Tiefenmaske als Overlay
    Unten rechts: Bild mit Koordinatensystem
    '''
    tile_h, tile_w = 360, 640
    img_with_system = original_combined  # Fallback für Greif-Logik
    
    # --- Oben links: Original + Konturen ---
    try:
        tile_tl = original_combined.copy()
        if len(contours_analysis) > 0:
            cv2.drawContours(tile_tl, contours_analysis, -1, (0, 255, 0), 2)
            for i, c in enumerate(contours_analysis):
                M = cv2.moments(c)
                if M.get('m00', 0) != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    cv2.circle(tile_tl, (cx, cy), 6, (0, 0, 255), -1)
                    cv2.putText(tile_tl, f"#{i}", (cx + 10, cy - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(tile_tl, f"Bloecke: {len(contours_analysis)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            print(f"Gefundene Konturen: {len(contours_analysis)}")
        else:
            cv2.putText(tile_tl, "Keine Bloecke", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            print("Keine Konturen gefunden")
        tile_tl = cv2.resize(tile_tl, (tile_w, tile_h))
    except Exception:
        tile_tl = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cv2.putText(tile_tl, "Konturen N/A", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # --- Oben rechts: Kanten (Edges) ---
    try:
        edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cv2.putText(edges_color, "Edges (Canny+Depth)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tile_tr = cv2.resize(edges_color, (tile_w, tile_h))
    except Exception:
        tile_tr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cv2.putText(tile_tr, "Edges N/A", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # --- Unten links: Tiefenmaske als Overlay ---
    try:
        if depth_mask is not None:
            if depth_mask.max() > 0:
                mask_vis = (depth_mask.astype(np.float32) / depth_mask.max() * 255).astype(np.uint8)
            else:
                mask_vis = depth_mask.astype(np.uint8)
            mask_color = np.zeros((mask_vis.shape[0], mask_vis.shape[1], 3), dtype=np.uint8)
            mask_color[:, :, 1] = mask_vis  # Grüner Kanal
            bg = (original_combined * 0.3).astype(np.uint8)
            mask_overlay = cv2.addWeighted(bg, 1.0, mask_color, 0.7, 0)
            cv2.putText(mask_overlay, "Tiefenmaske", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            tile_bl = cv2.resize(mask_overlay, (tile_w, tile_h))
        else:
            tile_bl = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            cv2.putText(tile_bl, "Keine Tiefenmaske", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
    except Exception:
        tile_bl = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cv2.putText(tile_bl, "Maske N/A", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # --- Unten rechts: Bild mit Koordinatensystem ---
    try:
        contour_img = original_combined.copy()
        if len(contours_analysis) > 0:
            cv2.drawContours(contour_img, contours_analysis, -1, (0, 255, 0), 2)
            cdf.save_contours(contours)
        img_with_points = cdf.draw_centroids(contour_img, momentencalc)
        img_with_system = cdf.draw_coordinate_system_to_moments(img_with_points, path_blockdata, path_contours)
        cv2.putText(img_with_system, "Koordinaten", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        tile_br = cv2.resize(img_with_system, (tile_w, tile_h))
    except Exception:
        tile_br = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cv2.putText(tile_br, "Koordinaten N/A", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        img_with_system = original_combined
    
    # --- 2x2 Grid zusammenbauen und anzeigen ---
    top_row = np.hstack((tile_tl, tile_tr))
    bottom_row = np.hstack((tile_bl, tile_br))
    debug_view = np.vstack((top_row, bottom_row))
    cv2.imshow("Debug View", debug_view)

    '''
    ===== GREIF-LOGIK =====
    Lade erkannte Blöcke und greife wenn aktiviert
    '''
    if enable_gripper:
        try:
            with open(path_blockdata, "r") as f:
                block_data = json.load(f)
            
            if block_data and len(block_data) > 0:
                block = block_data[0]
                print(f"\n✓ Block erkannt: ID={block['id']}, Center={block['center']}, Angle={block['angle']:.1f}°")
                
                print(f"🎯 Block {block['id']} erkannt - starte Greif-Vorbereitung...")

                # ===== VALIDIERUNGEN =====
                center = block['center']
                if not isinstance(center, (list, tuple)) or len(center) < 2:
                    print(f"⚠️  Ungültige Block-Center-Format: {center}")
                    return img_with_system
                
                try:
                    pixel_x, pixel_y = float(center[0]), float(center[1])
                except (ValueError, TypeError):
                    print(f"⚠️  Konvertierung von Pixel-Koordinaten fehlgeschlagen")
                    return img_with_system
                
                # Prüfe Pixel-Grenzen
                if not (0 <= pixel_x < 1280) or not (0 <= pixel_y < 720):
                    print(f"⚠️  Pixel-Koordinaten außerhalb Bildgrenzen: ({pixel_x}, {pixel_y})")
                    return img_with_system
                
                # Hole Tiefenwert am Block-Mittelpunkt
                try:
                    block_depth = int(depth_image[int(pixel_y), int(pixel_x)])
                except (IndexError, ValueError):
                    print(f"⚠️  Fehler beim Auslesen der Tiefe")
                    return img_with_system
                
                # Prüfe Tiefenwert-Gültigkeit
                if block_depth <= 0 or block_depth > 2000:
                    print(f"⚠️  Ungültiger Tiefenwert: {block_depth} mm (erwartet 0-2000mm)")
                    return img_with_system
                
                # ===== PREVIEW-FUNKTION =====
                current_cobot_pos = gripper.get_current_position() if gripper and gripper.arm else cobot_position
                world_x, world_y, world_z = gripper.converter.pixel_to_world(
                    pixel_x, pixel_y, block_depth,
                    current_cobot_pos[0], current_cobot_pos[1], current_cobot_pos[2]
                )
                
                print(f"\n{'='*60}")
                print(f"GREIF-VORSCHAU für Block {block['id']}")
                print(f"{'='*60}")
                print(f"Pixel-Koordinaten:  ({pixel_x:.1f}, {pixel_y:.1f})")
                print(f"Tiefenwert:         {block_depth} mm")
                print(f"Winkel (Rotation):  {block['angle']:.1f}°")
                print(f"\nAktuelle Cobot-Pos: ({current_cobot_pos[0]:.1f}, {current_cobot_pos[1]:.1f}, {current_cobot_pos[2]:.1f})")
                print(f"Ziel-Weltkoords:    ({world_x:.1f}, {world_y:.1f}, {world_z:.1f})")
                print(f"Greif-Höhe (über):  {gripper.grasp_height_above} mm")
                print(f"Anhebe-Höhe:        100 mm")
                print(f"{'='*60}")
                
                # Zeige Frame mit Block-Rechteck
                try:
                    preview_frame = original_combined.copy()
                    if 'width' in block and 'height' in block:
                        w, h = int(block['width']), int(block['height'])
                        x1 = int(pixel_x - w/2)
                        y1 = int(pixel_y - h/2)
                        x2 = int(pixel_x + w/2)
                        y2 = int(pixel_y + h/2)
                        cv2.rectangle(preview_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.circle(preview_frame, (int(pixel_x), int(pixel_y)), 10, (0, 255, 0), -1)
                        cv2.putText(preview_frame, f"Block {block['id']}", (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.imshow("Block Greif-Vorschau", preview_frame)
                except Exception as e:
                    print(f"⚠️  Fehler beim Anzeigen Vorschau: {e}")
                
                print(f"\n🤖 Greife Block {block['id']} automatisch in 2 Sekunden...")
                print(f"   (Drücke 'q' im Bildfenster zum Abbrechen)")
                key = cv2.waitKey(2000) & 0xFF
                if key == ord('q'):
                    print("Abgebrochen")
                    cv2.destroyWindow("Block Greif-Vorschau")
                    return img_with_system
                
                cv2.destroyWindow("Block Greif-Vorschau")
                
                # ===== GREIF-SEQUENZ =====
                if gripper and gripper.arm:
                    print("Starte Greif-Sequenz...")
                    success = gripper.grasp_block(
                        block_center_x=pixel_x,
                        block_center_y=pixel_y,
                        block_depth_mm=block_depth,
                        cobot_x=current_cobot_pos[0],
                        cobot_y=current_cobot_pos[1],
                        cobot_z=current_cobot_pos[2],
                        lift_height=100,
                        block_angle=block.get('angle', 0.0)
                    )

                    if success:
                        print("✓ Block erfolgreich gegriffen!")
                    else:
                        print("✗ Greif-Operation fehlgeschlagen")
                else:
                    print("⚠️  Greifer nicht initialisiert oder nicht verbunden")
                    
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"Fehler beim Greifen: {e}")
            import traceback
            traceback.print_exc()

    '''
    Speichern und Rückgabe
    '''

    return img_with_system
