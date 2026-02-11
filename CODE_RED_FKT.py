import cv2
import numpy as np
import os
import json
import pyrealsense2 as rs
import time
import CODE_RED_Orientierung as cdo


"""
------------------------------------------------
Allgemeine Funktionen des Codes
------------------------------------------------
"""

def imgOrReal():
    print("Wollen sie ein Bild (1) oder livebild (2)")
    try:
        inputtype = input()
        if inputtype == 1:
            img = Single_Frame_input()
            return img
        elif inputtype == 2:
            return True
        
    except:
        print("keine Valide Option probiert es nochmal")








"""
------------------------------------------------
Bildverarbeitung / Bildgewinnunng
------------------------------------------------
"""

#input einzelnes Bild
def Single_Frame_input():
    imgfolder = r'/STORAGE/IMG/color_20260124_145313_624532.png'
    FilesInFolder = os.listdir(imgfolder)
    imgfilter = [f for f in FilesInFolder if f.endswith(('.png', 'jpg','jpeg'))]
    if imgfilter:
        first_img_path = os.path.join(imgfolder, imgfilter[3])
        single_frame = cv2.imread(first_img_path)
        print("bild wurde geladen")
        return single_frame
    else: 
        print("kein Bildgefunden")



# Init und config Realsense
def Cam_Config():
    pipeline = rs.pipeline()
    config = rs.config()
    print("Init done")
    # Streams konfigurieren
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    print("config done")
    return pipeline, config


# erstellen eines Alignobjektes
def create_align_objekt():
    
    aligne_to = rs.stream.color
    print("align done")
    return rs.align(aligne_to)

# Pipeline starten
def start_pipeline(pipeline, config):
    profile = pipeline.start(config)
    print("RealSense funktioniert")
    #ToDo: abbruchfunktion und Fehlermeldung
    return profile 

# Input + align
def Input_Align(align_objekt, pipeline):
    frames = pipeline.wait_for_frames()
    aligned_frames = align_objekt.process(frames)
 

    depth_fr = aligned_frames.get_depth_frame()
    color_fr = aligned_frames.get_color_frame()
    return depth_fr, color_fr

#Convert Input Frames (depth/ color) to Numpy Array
def Convert_Inp_To_NP(depth_fr, color_fr):
    #abbruchfunktion wenn kein Frame

    print(depth_fr, color_fr)
    if depth_fr is None:
        print("depth_fr is none")
        color_im = np.asanyarray(color_fr.get_data())
        return color_im
    elif color_fr is None:
        print("color_fr is none")
        depth_im = np.asanyarray(depth_fr.get_data())
        return depth_im
    elif not depth_fr is None and not color_fr is None:
        print("color+depth available")
     #normale umwandlung
        print("normale umwandlung INP to NP")
        depth_im = np.asanyarray(depth_fr.get_data())
        color_im = np.asanyarray(color_fr.get_data())
        print("before convert return")
        return depth_im, color_im
    else: 
        print("Bilder konnten nicht umgewandelt werden")

# Depth filter zum Ausschluss bestimmter tiefen 
# Filter Pick up: 0-300
# Filter search : 600-700
def Depth_filter(min_depth, max_depth, depth_im):
    depth_mm = depth_im.astype(np.float32)
    
    valid_mask = depth_im > 0
    range_mask = (depth_mm >= min_depth) & (depth_mm <= max_depth)
    final_mask = valid_mask & range_mask
    return final_mask  



def combine_image(final_mask, color_im, depth_im):
    if color_im is not None and depth_im is not None:
        # 1. Farbbild nur anzeigen, wo die Maske True ist
        filtered_color = np.where(final_mask[..., np.newaxis], color_im, 0)

        # 2. Tiefenbild für Visualisierung: Nur gültige Werte im Bereich
        depth_mm = depth_im.astype(np.float32)
        # Erstelle ein Tiefenbild nur für den Bereich (nicht die Maske!)
        depth_for_display = np.where(final_mask, depth_mm, 0)  # Nur im Bereich, sonst 0

        # 3. Farbvisualisierung (nur für Anzeige!)
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_for_display, alpha=0.03),
            cv2.COLORMAP_JET
        )

        # 4. Bilder nebeneinander zeigen
        combined_image = np.hstack((filtered_color, depth_colormap))
        return combined_image
    return False

# Anzeigen der Bilder
def show_img(combined_image):
    if combined_image is not None:
        cv2.imshow("RealSense ColorImage with Depthcolormap", combined_image)
        
        return True
    return False



# Exit Funktion 
def Exit_Fkt():
    return cv2.waitKey(1) & 0xFF == ord('q')

# Pipeline Stoppen
def stop_pipeline(pipeline):
    pipeline.stop()
    cv2.destroyAllWindows()


 


"""------- FKTs: Kantendetektion --------------"""

def BGRtoGREY(rawstack):
    if rawstack is not None:
        greyimg = cv2.equalizeHist(cv2.cvtColor(rawstack, cv2.COLOR_BGR2GRAY))
        return greyimg
    else:
        print("BGRtoGrey didnt work img is None")
    

# Bilateral Blur (Noice Reduction without detaillost) 
def BiBlur_Fkt(combined_img  ):
    # Optimierte Parameter: kleinere d für schnellere Verarbeitung, höhere Sigma für bessere Rauschunterdrückung
    Blur_img = cv2.bilateralFilter(combined_img, d=7, sigmaColor=85, sigmaSpace=85)
    return Blur_img

"""
#CLAHE (Contrast Limited Adaptive Histogram Equalization) Funktion
def CLAHE_Filter(PRECLAHE, a, b):
    clahe = cv2.createCLAHE(clipLimit=a, tileGridSize=(b,b))
    cl1 = clahe.apply(PRECLAHE)
    return cl1 
"""
def CLAHE_Filter(image):
    """
    CLAHE auf L-Kanal im LAB-Farbraum
    """
    # Konvertiere zu LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Anwenden von CLAHE auf L-Kanal
    # Bessere Balance zwischen Kontrasterhöhung und Artefaktvermeidung
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    
    # Zusammenfügen
    lab_clahe = cv2.merge([l_clahe, a, b])
    
    # Zurück zu BGR
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    return enhanced

import cv2
import numpy as np

def FillBlack(combined):
    img = combined.copy()
    mask = np.zeros((img.shape[0]+2, img.shape[1]+2), np.uint8)
    
    # Finde einen Startpunkt in der schwarzen Fläche
    # Schwarze Flächen: dunkle Pixel (RGB < 30)
    black_mask = (img[:, :, 0] < 30) & (img[:, :, 1] < 30) & (img[:, :, 2] < 30)
    if np.any(black_mask):
        y, x = np.where(black_mask)
        start_point = (x[0], y[0])  
    else:
        start_point = (10, 10)  
    cv2.floodFill(img, mask, start_point, (0, 0, 0), loDiff=0, upDiff=255, flags=4)
    
    return img



# Gauß Blur
def GaußBlur_Fkt(BiBlured_img):
    GaußBlur_img = cv2.GaussianBlur(BiBlured_img,(15,15),0)
    return GaußBlur_img 


#median Blur
def MedianBlurr(combined_img, amp):
    # Sicherstelle, dass kernel_size ungerade ist (Anforderung von medianBlur)
    kernel_size = amp if amp % 2 == 1 else amp + 1
    medianB = cv2.medianBlur(combined_img, kernel_size)
    return medianB

# Kantenerkennung: 
def detect_edges(Blur_img, min, max):
    if len(Blur_img.shape) == 3:
        gray = cv2.cvtColor(Blur_img, cv2.COLOR_BGR2GRAY)
    else: 
        gray = Blur_img
    
    Edges = cv2.Canny(gray,min, max, apertureSize=3)

    return Edges

# Konturen Erkennen:
def find_contours(edges):
    contour, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contour
    

# Konturen Analysieren 
def analysze_contour(contours, min_area = 600):
    """
    Filter Konturen nach Fläche. Optimierter Wert für robustere und sensiblere Objekterkennung.
    """
    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            valid_contours.append(contour)
    return valid_contours

def save_contours(contours, path):
    """
    Speichert Konturen in JSON.
    
    :param contours: Liste von Konturen (np.array)
    :param output_json: Pfad zur Ausgabedatei
    """
    output_json = path
    # Konvertiere Konturen in Liste
    contours_list = []
    
    for i, contour in enumerate(contours):
        # Konvertiere Array zu Liste und füge ID hinzu
        contours_list.append({
            "id": i,
            "contour": contour.tolist()
        })
    print("umschreiben hat geklappt")
    
    
    # JSON speichern
    with open(output_json, "w") as f:
        json.dump(contours_list, f, indent=4)

    print(f"Konturen gespeichert in: {output_json}")
    print(f"Anzahl der Konturen: {len(contours_list)}")


def calculate_centroids(contours_input ):
    """
    Berechnet Mittelpunkt jeder Kontur.
    
    :param contours: Liste von Konturen
    :return: Liste von Dictionaries mit Mittelpunkt und Fläche
    """
    
    
    contours = contours_input

    centroids = []

    for i, contour in enumerate(contours):
        M = cv2.moments(contour)
        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        area = M["m00"]

        centroids.append({
            "id": i,
            "cx": cx,
            "cy": cy,
            "area": area
        })

    return centroids

def save_centroids_to_json(centroids, path):
    """
    Speichert Mittelpunkte in JSON.
    
    :param centroids: Liste von Dictionaries
    :param output_json: Pfad zur Ausgabedatei
    """
    output_json = path
    with open(output_json, "w") as f:
        json.dump(centroids, f, indent=4)

    print(f"Mittelpunkte gespeichert in: {output_json}")
    print(f"Anzahl der Mittelpunkte: {len(centroids)}")

"""
def load_centroids_from_json(path):
    
    json_path = path
    with open(json_path, "r") as f:
        centroids_list = json.load(f)

    # Konvertiere Liste in np.array
    centroids = []
    for centroid in centroids_list:
        centroids.append(np.array(centroid, dtype=np.int32))

    return centroids

"""

def load_centroids_from_json(path):
    """
    Lädt Zentroide aus einer JSON-Datei mit Format:
        [
          {"id": 0, "cx": 745, "cy": 285, "area": 7964.0},
          ...
        ]

    :param path: Pfad zur JSON-Datei
    :return: NumPy-Array der Form (N, 2) mit [cx, cy] Koordinaten
    """
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"JSON-Datei nicht gefunden: {path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Fehler beim Parsen der JSON-Datei: {e}")

    # Prüfe, ob data eine Liste ist
    if not isinstance(data, list):
        raise ValueError("JSON muss eine Liste von Zentroid-Objekten sein.")

    # Extrahiere cx und cy aus jedem Objekt
    centroids = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"Ungültiges Element in Liste: {item}")
        if "cx" not in item or "cy" not in item:
            raise ValueError(f"Koordinaten fehlen in Objekt: {item}")
        try:
            cx = int(item["cx"])
            cy = int(item["cy"])
            centroids.append([cx, cy])
        except (TypeError, ValueError) as e:
            raise ValueError(f"Fehler beim Extrahieren von cx/cy: {item}. Fehler: {e}")

    # Konvertiere in NumPy-Array
    return np.array(centroids, dtype=np.int32)








def draw_centroids(image, centroids, color=(0, 0, 255), radius=5):
    """
    Zeichnet die Mittelpunkte in das Bild.
    
    :param image: Eingabebild (BGR)
    :param centroids: Liste von Dictionaries mit 'cx', 'cy', 'area'
    :param color: Farbe des Punktes (BGR)
    :param radius: Radius des Punktes
    :return: Bild mit eingezeichneten Punkten
    """
    img_with_points = image.copy()

    for centroid in centroids:
        cx, cy = centroid["cx"], centroid["cy"]
        cv2.circle(img_with_points, (cx, cy), radius, color, -1)  # Rot, gefüllt
        cv2.putText(img_with_points, f"({cx},{cy})", (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return img_with_points



def load_contours_from_json(path):
    """
    Lädt Konturen aus JSON.
    Format: [{"id": 0, "contour": [[[x,y], ...]]}, ...]
    
    :param path: Pfad zur JSON-Datei
    :return: Liste von Konturen
    """
    with open(path, "r") as f:
        contours_list = json.load(f)

    # Konvertiere Liste in np.array
    contours = []
    for item in contours_list:
        # Falls Item ein Dictionary mit "contour" Schlüssel ist
        if isinstance(item, dict) and "contour" in item:
            contour = item["contour"]
        else:
            # Falls Item direkt die Kontur ist
            contour = item
        
        contours.append(np.array(contour, dtype=np.int32))

    return contours



def clear_json_file():
    """
    Überschreibt JSON-Datei mit leerem Inhalt.
    
    :param json_path: Pfad zur JSON-Datei
    """
    json_path =  r"/STORAGE/save_contours.json"
    with open(json_path, "w") as f:
        json.dump([], f)  # Leere Liste schreiben

    print(f"✅ JSON-Datei geleert: {json_path}")





def get_height_from_realsense(x, y, width=1280, height=720):
    """
    Gibt die Höhe (Tiefe) an Position (x, y) aus der RealSense-Kamera zurück.
    
    :param x: X-Koordinate
    :param y: Y-Koordinate
    :param width: Bildbreite (Standard: 1280)
    :param height: Bildhöhe (Standard: 720)
    :return: Höhe in mm (int), oder None bei Fehler
    """
    # Pipeline konfigurieren
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)

    try:
        # Pipeline starten
        pipeline.start(config)
        print("RealSense-Stream gestartet")

        # Warte auf Bilder
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            print(" Kein gültiges Bild erhalten")
            return None

        # Tiefenbild in NumPy konvertieren
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Prüfe, ob Koordinaten im Bild sind
        if x < 0 or x >= depth_image.shape[1] or y < 0 or y >= depth_image.shape[0]:
            print(f"Fehler: Koordinaten ({x}, {y}) liegen außerhalb des Bildes")
            return None

        # Höhe aus Tiefenbild lesen
        height_mm = depth_image[y, x]

        return height_mm

    except Exception as e:
        print(f"Fehler: {e}")
        return None

    finally:
        # Pipeline stoppen
        pipeline.stop()


def draw_coordinate_system_to_moments(img_with_points, path_blockdata, path_contours):
    
    blockdata = cdo.load_data(path_blockdata)
    contours = cdo.load_data(path_contours)
    oriented_img = img_with_points.copy()
    

    

    if len(contours) > 0:
        print("Berechne und zeichne Koordinatensysteme für gefundene Blöcke...")
        for i, block in enumerate(blockdata):
            try:
                
                
              
                # Zeichne Koordinatensystem
                center = block['center']
                angle = block['angle']
                main_axis_x = block['main_axis_x']
                main_axis_y = block['main_axis_y']
                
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
                
                
                
                
                
            except Exception as e:
                print(f"Fehler bei Berechnung für Block {i}: {e}")
                continue
    
    return oriented_img
    