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
        # Canny-Schwellen: niedrigere Werte für bessere Block-Erkennung
        # Tests zeigten dass 20/60 deutlich mehr Konturen findet als adaptive Werte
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
                    # depth_image is uint16 in mm; compute Laplacian and threshold
                    d = depth_image.astype('float32')
                    # Set invalid pixels (0) to NaN to avoid edge artifacts at holes
                    d[depth_image == 0] = np.nan
                    lap = cv2.Laplacian(d, cv2.CV_32F)
                    lap_abs = np.abs(lap)
                    # Use lower percentile and cap threshold to reasonable value
                    valid_lap = lap_abs[~np.isnan(lap_abs) & (lap_abs > 0)]
                    if valid_lap.size > 0:
                        thr = min(500.0, np.percentile(valid_lap, 85))  # Cap at 500mm gradient
                    else:
                        thr = 50.0
                    depth_edges = (lap_abs >= max(10.0, thr * 0.3)).astype('uint8') * 255
                    depth_edges = np.nan_to_num(depth_edges, nan=0).astype('uint8')
                    depth_edges_vis = depth_edges
                    
                    # Use OR instead of AND to preserve color edges AND add depth edges
                    edges = cv2.bitwise_or(edges, depth_edges)
                    print(f"  Depth-edge integration: {valid_depth_pct:.1f}% valid, thr={thr:.1f}, added {np.count_nonzero(depth_edges)} depth-edge pixels")
                else:
                    print(f"  Depth-edge skipped: nur {valid_depth_pct:.1f}% gültige Pixel")
        except Exception as e:
            print(f"  Depth-edge Fehler: {e}")

        contours = cdf.find_contours(edges)
        ChSum +=1

        # Save debug images: edges, depth_edges and pre-filter contours
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
        os.makedirs(results_dir, exist_ok=True)
        try:
            # edges normalize for saving
            edges_vis = (edges.astype(np.uint8))
            cv2.imwrite(os.path.join(results_dir, 'edges_debug.png'), edges_vis)
            if depth_edges_vis is not None:
                cv2.imwrite(os.path.join(results_dir, 'depth_edges_debug.png'), depth_edges_vis)
            # draw all contours (pre-filter)
            pre_contour_img = combined.copy()
            cv2.drawContours(pre_contour_img, contours, -1, (255,0,0), 1)
            cv2.imwrite(os.path.join(results_dir, 'contours_pre_filter.png'), pre_contour_img)
        except Exception:
            pass

        # Relaxierte Filter für robustere Erkennung bei verrauschten Konturen
        # min_solidity: 0.72→0.55, min_extent: 0.45→0.35, allow_vertices=None (deaktiviert)
        contours_analysis = cdf.analysze_contour(contours, min_area=400, min_solidity=0.55, min_extent=0.35, aspect_ratio_range=(0.3,3.5), allow_vertices=None, length_ratio_range=(1.0,3.5), min_saturation=20, color_image=CLAHE_Combined)
        ChSum +=1
        
        # NEUE LOGIK: Tiefenmaske am Ende anwenden um Konturen zu filtern
        if depth_mask is not None:
            # Robustere Prüfung: nicht nur Schwerpunkt, sondern tatsächliche Überlappung
            # Normiere die Tiefenmaske auf uint8 (0/255)
            if depth_mask.dtype == bool:
                mask_u8 = (depth_mask.astype(np.uint8) * 255)
            else:
                mask_u8 = (depth_mask.astype(np.uint8))

            # Scoring-Funktion für Konturen
            def score_contour(c: np.ndarray, depth_img: np.ndarray, mask_u8: np.ndarray) -> dict:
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

                # Depth stats inside contour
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

                # Estimate physical width/height in mm using camera calibration
                try:
                    from coord_calc import CoordinateConverter
                    calib = CoordinateConverter().calibration
                    # estimate using bounding box pixel size at depth mean
                    feat['est_w_mm'] = (float(w) * feat['depth_mean']) / calib.fx if feat['depth_mean']>0 else 0.0
                    feat['est_h_mm'] = (float(h) * feat['depth_mean']) / calib.fy if feat['depth_mean']>0 else 0.0
                except Exception:
                    feat['est_w_mm'] = 0.0
                    feat['est_h_mm'] = 0.0

                # Heuristisches Scoring (gewichtet)
                a_norm = min(1.0, area / 20000.0)
                s = feat['solidity']
                e = feat['extent']
                aspect_score = 1.0 if 0.6 <= feat['aspect'] <= 1.5 else max(0.0, 1.0 - abs(feat['aspect'] - 1.0) / 2.0)
                depth_consistency = np.exp(-feat['depth_std'] / 50.0) if feat['depth_std'] < 9998 else 0.5
                overlap_score = 1.0 if feat['overlap_pixels'] >= 200 and feat['overlap_ratio'] >= 0.30 else 0.0

                score = (0.28 * a_norm) + (0.23 * s) + (0.14 * e) + (0.10 * aspect_score) + (0.10 * depth_consistency) + (0.10 * overlap_score) + (0.05 * min(1.0, feat['est_w_mm']/100.0))
                feat['score'] = float(score)

                # Physische Größen-Filter (Defaults, können durch UI gespeichert werden in results/filters_config.json)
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

                # Überprüfe die geschätzten physischen Maße
                if (feat['est_w_mm'] > 0 and (feat['est_w_mm'] < min_w or feat['est_w_mm'] > max_w)) or \
                   (feat['est_h_mm'] > 0 and (feat['est_h_mm'] < min_h or feat['est_h_mm'] > max_h)):
                    # außerhalb erlaubter physischer Größe → ablehnen
                    feat['accepted'] = False
                    # sänke Score leicht als Indikator
                    feat['score'] = float(min(feat['score'], 0.5))

                else:
                    feat['accepted'] = feat['score'] >= 0.65

                return feat

            scored = []
            for idx, contour in enumerate(contours_analysis):
                feats = score_contour(contour, depth_image, mask_u8)
                feats['id'] = idx
                scored.append((contour, feats))

            # Filter nach Score
            filtered_contours = [c for c, f in scored if f['accepted']]

            # Speichere Scoring CSV und Overlay
            results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'STORAGE', 'debug', 'results'))
            os.makedirs(results_dir, exist_ok=True)
            csv_path = os.path.join(results_dir, 'detection_scores.csv')
            overlay = combined.copy()
            with open(csv_path, 'w', newline='') as csvfile:
                fieldnames = ['id','area','solidity','extent','aspect','depth_mean','depth_std','overlap_pixels','overlap_ratio','est_w_mm','est_h_mm','score','accepted']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for c, f in scored:
                    # include est_w_mm/est_h_mm in CSV
                    row = {k: f.get(k, '') for k in fieldnames}
                    row['est_w_mm'] = f.get('est_w_mm','')
                    row['est_h_mm'] = f.get('est_h_mm','')
                    writer.writerow(row)
                    # overlay drawing
                    M = cv2.moments(c)
                    if M.get('m00',0) != 0:
                        cx = int(M['m10']/M['m00'])
                        cy = int(M['m01']/M['m00'])
                    else:
                        cx, cy = 0, 0
                    color = (0,255,0) if f['accepted'] else (0,0,255)
                    cv2.drawContours(overlay, [c], -1, color, 2)
                    # annotate with score + estimated width
                    text = f"{f['score']:.2f} {int(f.get('est_w_mm',0))}mm"
                    cv2.putText(overlay, text, (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.imwrite(os.path.join(results_dir, 'detection_scores.png'), overlay)

            contours_analysis = filtered_contours
            print(f"Nach Tiefenmaske+Scoring: {len(contours_analysis)} Konturen verbleibend")
        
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




