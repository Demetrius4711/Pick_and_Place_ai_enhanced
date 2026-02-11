# Pick-and-Place (PR3) — Projekt-Dokumentation

Kurz: Dieses Repository steuert eine Pick-&-Place-Pipeline mit einer Intel RealSense D435 Kamera und einem XArm6 (mit Greifer). Es enthält Bildverarbeitung, Kontur-/Momentenanalyse, Orientierungsberechnung, Pixel→Welt-Koordinatentransformation und Greifersteuerung.

Inhalt dieser Dokumentation
- Projekt-Übersicht und Architektur
- Voraussetzungen und Installation
- Ausführen des Systems (Kurztest + Produktivlauf)
- Beschreibung der wichtigsten Dateien und Funktionen
- Bildverarbeitungs-Pipeline: Filter und Parameter (wo ändern)
- Koordinatensystem, Transformationen und Kalibrierung
- Greifer- / XArm-Integration: API und Ablauf
- JSON-Formate (Storage)
- Fehlerbehebung / Diagnosen
- Empfohlene weitere Schritte

---

**Projekt-Übersicht & Architektur**

Ziel
- Erkennung rechteckiger Blöcke auf einer Fläche, Bestimmung ihrer Mittelpunkte und Orientierung und anschließendes Greifen/Liften mittels XArm6.

Hauptkomponenten
- Kamera-Interface: RealSense-Stream, Alignment → (`CODE_RED_FKT.py`) 
- Bildverarbeitungs-Pipeline: Filter → Kanten → Konturen → Momente → Orientierung (`proc_pipe.py`, `CODE_RED_FKT.py`, `CODE_RED_Orientierung.py`)
- Koordinatentransformation: Pixel→Welt mit Kameraparametern und Z-Offset (`coord_calc.py`)
- Greifer-Integration: XArm6 SDK Wrapper mit Greifroutine (`block_gripper.py`, `CODE_RED_Cobot.py`)
- Orchestrator / Hauptaufruf: `cam_pipeline.py` und `CODE_RED_MAIN.py`
- Storage: JSON-Dateien unter `STORAGE/` für Konturen, Zentren, Blockinfos
- Tests/Diagnose: `test_xarm_connection.py` (Netzwerk + SDK check), weitere `test_*.py` Dateien

---

**Voraussetzungen (Environment)**
- OS: Linux (entwickelt/testet unter Ubuntu-ähnlich)
- Python 3.10+ (virtuelle Umgebung empfohlen)

Wesentliche Python-Pakete (installierbar in venv):
- opencv-python
- numpy
- pyrealsense2
- xarm-sdk
- (optional) other dev packages in your venv

Beispiel (in Projekt-Root):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python numpy pyrealsense2 xarm-sdk
```

---

**Schnellstart / Tests**

1) Diagnose XArm-Verbindung:

```bash
source .venv/bin/activate
python test_xarm_connection.py
```

2) Kurzer Lauf der Pipeline (Dry run / Preview):

```bash
source .venv/bin/activate
python CODE_RED_MAIN.py
# oder: python cam_pipeline.py (je nach Entrypoint im Projekt)
```

Wenn du nur ein kurzes Timeout möchtest, ändere in `CODE_RED_MAIN.py` den `S` Parameter (Laufzeit in Sekunden) oder füge `timeout`-Mechanik hinzu.

---

**Wichtige Dateien — was macht jede Datei (Kurzbeschreibung + Schlüssel-APIs)**

- `CODE_RED_MAIN.py`
  - Entrypoint für Produktivlauf. Ruft `cam_pipeline.CamCall(...)` auf mit Parametern `S`, `filterdepth`, `enable_gripper`, `cobot_position`.
  - Aktuelle Parameter:
    - `S=50` (Laufzeit in Sekunden)
    - `filterdepth=(0, 15000)` (erweiterte Tiefenbereich für bessere Autorange, 0-15000 mm)
    - `enable_gripper=True` (Automatische Greiferintegration)
    - `cobot_position=(35, 346, 290)` (aktuelle Cobot-Referenzposition)
  - Tipp: Parameter `enable_gripper=True/False` steuert Greiferintegration.

- `cam_pipeline.py`
  - Orchestriert Kamerastream, Depth-Mask-Generierung, Pipeline-Instanziierung und (falls aktiviert) Gripper-Aufrufe.
  - Schlüssel: `CamCall(S, filterdepth, enable_gripper=False, cobot_position=(0,0,0))`.
  - Dort wird `BlockDetectionPipeline` (aus `block_gripper.py`) genutzt, Depth-Range adaptiv bestimmt und `proc_pipe.img_processing()` aufgerufen.

- `CODE_RED_FKT.py`
  - Utilities: Camera setup, frame conversion, Depth-filter, Kombination, Filterfunktionen (Bilateral, Median, CLAHE), Canny, Contour-Funktionen, JSON I/O für Konturen/zentroids.
  - Zu ändernde Filter-Parameter (aktuelle, optimierte Werte):
    - `BiBlur_Fkt`: Bilateral `d=7, sigmaColor=85, sigmaSpace=85` (reduziert auf d=7 für schnellere Verarbeitung)
    - `CLAHE_Filter`: `clipLimit=2.5, tileGridSize=(8,8)` (sanftere Kontrastübergänge, weniger Artefakte)
    - `MedianBlurr(img, amp)`: Kernelgröße `amp` (jetzt mit automatischer Validierung auf ungerade Größe)
    - `detect_edges(img, min, max)`: Canny thresholds (aktuell adaptiv berechnet in `proc_pipe.py`)
    - `analysze_contour(contours, min_area=600)`: minimale Fläche (erhöht auf 600 für stabilere Detektion)
  - JSON Funktionen:
    - `save_contours(contours, path)` speichert als [{'id':i,'contour':[[x,y],...]}, ...]
    - `save_centroids_to_json(centroids, path)` speichert Zentroid-Listen
    - `load_contours_from_json(path)` lädt beide Formate (dict mit 'contour' oder rohe Arrays)

- `proc_pipe.py`
  - Bildverarbeitungs-Pipeline (Filter → CLAHE → adaptive Canny → Konturanalyse → Momentenberechnung → Orientierung)
  - Wichtig: Die Tiefenmaske (`depth_mask`) wird jetzt NACH der Filter-/Kantverarbeitung auf Konturen angewendet, damit Filterarbeiten nicht von Maskenrändern beeinträchtigt werden.
  - Anzeige-Fenster: `RAW`, `Done Filter`, `Edges`, `Tiefenmaske`, `Konturen`, `img mit Mittelpunkten`, `Bild mit Koordinaten`.
  - Aktuelle Canny-Parameter (adaptiv):
    - sigma: 0.5 (erhöht von 0.33 für aggressivere Kantenerkennung)
    - fallback Schwellen: 25..120 (reduziert von 30..120)
    - min Differenz-Check: 25 (erhöht von 20)

- `CODE_RED_Orientierung.py`
  - Berechnung der Blockorientierung: `calculate_block_orientation_vektor(contours_analys, path_json_moments)`
  - Schreibt Winkel, Achsenvektoren und `center` ins JSON (via `update_json_with_blockdata`).
  - Wichtig: Erwartet Zentroid-JSON-Format mit `cx`, `cy` Einträgen.

- `coord_calc.py`
  - Enthält `CameraCalibration` und `CoordinateConverter`.
  - Wichtige Parameter: fx, fy (~610), cx, cy (Bildmitte), `camera_offset_z = -70` mm.
  - Methoden: `pixel_to_world(cx, cy, depth_mm, cobot_position)` und Batch-Varianten.
  - Hinweis: Prüfe `camera_offset_z` mit realistischer Kalibrierung.

- `block_gripper.py`
  - `BlockDetectionPipeline`: Hilfsmethoden zur automatischen Depth-Range Bestimmung und Anpassung von Filterparametern.
  - `XArmBlockGripper`: Wrapper um `xarm-sdk` mit Methoden `connect()`, `open_gripper()`, `close_gripper()`, `move_to_position()`, `grasp_block(...)`.
  - Greif-Ablauf (Standard): Move über Block → Öffnen → Absenken → Schließen → Anheben (Lift height default 100 mm).
  - Default-IP: `10.0.0.227` (konfigurierbar per Konstruktor).

- `CODE_RED_Cobot.py`
  - Ergänzende Cobot-spezifische Hilfen (z.B. direkte `XArmAPI`-Aufrufe). Zeigt Aufruf `XArmAPI('10.0.0.227')`.

- `STORAGE/`
  - `save_contours.json` — gespeichert mit `save_contours()`
  - `block_info.json`, `block_infos.json` — enthalten Zentroid- und Orientierungsergebnisse
  - `IMG/` — Beispiel-/gespeicherte Bilder

- Tests
  - `test_xarm_connection.py` — überprüft SDK-Installation, TCP-Port-Erreichbarkeit und Basis-API-Attribute.
  - Weitere Testfiles: `test_full_pipeline.py`, `test_orientation.py`, `test_xarm_connection.py`

---

**Bildverarbeitungs-Pipeline — detailliert (Flow & Parameter)**

1) Input & Align
   - `CODE_RED_FKT.Cam_Config()` → Streams aktiviert
   - `create_align_objekt()` → Align depth to color
   - `Input_Align()` → liefert `depth_frame`, `color_frame`

2) Convert → `Convert_Inp_To_NP()` → `depth_im` (uint16 z16) und `color_im` (BGR)

3) Depth Mask (optional)
   - `Depth_filter(min_depth, max_depth, depth_im)` → Maske (boolean) für Bereiche in [min_depth, max_depth]
   - Hinweis: Pipeline wendet Maske erst nach Kartierung/Filterung an; so bleiben Kanten intakt.

4) Filtering (Reihenfolge in `proc_pipe.img_processing()`)
   - `FillBlack()` — versucht große dunoptimierte Parameter: `d=7, sigmaColor=85, sigmaSpace=85`)
   - `MedianBlurr(..., amp=3)` — reduziert Rauschen ohne Kanten komplett zu verwischen (automatische Kernel-Validierung)
   - `CLAHE_Filter()` — CLAHE auf L-Kanal (optimiert: `clipLimit=2.5, tileGridSize=(8,8)`)

5) Kanten-Erkennung
   - `detect_edges(gray, lower, upper)` — Canny. In der aktuellen Implementierung werden `lower`/`upper` adaptiv gesetzt aus dem Median-Grauwert des CLAHE-Ausgangs (sigma=0.5). Fallback: `25/120`.
   - Diese aggressivere Einstellung ermöglicht bessere Block-Kantenerkennung
   - `detect_edges(gray, lower, upper)` — Canny. In der aktuellen Implementierung werden `lower`/`upper` adaptiv gesetzt aus dem Median-Grauwert des CLAHE-Ausgangs (sigma=0.33). Fallback: `30/120`.

6) Konturen & Filter600)` → entfernt sehr kleine Regionen (optimiert auf 600px für stabilere Objekterkennung
   - `find_contours(edges)` → contours
   - `analysze_contour(contours, min_area=500)` → entfernt sehr kleine Regionen (Standard jetzt 500px)
   - Falls `depth_mask` vorhanden: prüft, ob Konturmittelpunkt in Maske liegt und filtert sonst raus

7) Momente & Orientierung
   - `calculate_centroids()` → schreibt Zentroid-JSON
   - `calculate_block_orientation_vektor()` → berechnet Achsenvektor, Winkel, Hauptachsen, speichert in JSON via `update_json_with_blockdata()`

8) Anzeige & Speicherung
   - Mehrere `cv2.imshow()` Fenster für Debug/Visualisierung
   - Speichert `STORAGE/save_contours.json` und `STORAGE/block_info.json`

---

**Koordinatentransformation (Wichtig)**

Formel (kurz):
- Pixel-Normalisierung: x_n = (u - cx) / fx ; y_n = (v - cy) / fy
- Welt-Koordinate (Kamerarahmen): X_cam = x_n * Z ; Y_cam = y_n * Z ; Z_cam = Z + camera_offset_z
- Dann transformation in Cobot/World koordinaten durch Hinzufügen `cobot_position` Offset

Wichtige Parameter / Datei: `coord_calc.py` (fx, fy, cx, cy, camera_offset_z)
- Aktueller `camera_offset_z` = -70 mm. Prüfen mit Kalibrierung/Marker, um absolute Genauigkeit zu verbessern.

---

**Greifer / XArm Integration**

- IP-Konfiguration: Standard ist `10.0.0.227` (Ändern in `block_gripper.py` Konstruktor oder in `CODE_RED_Cobot.py`).
- Ablauf `grasp_block(center_x, center_y, depth_mm, cobot_position, lift_height=100)`:
  1. Pixel → Welt Konvertierung (mittels `CoordinateConverter`)
  2. Move to pre-grasp position (z = surface + safety_offset)
  3. Open gripper
  4. Move down to grasp position
  5. Close gripper
  6. Move up by `lift_height`
- Parameter, die du oft anpassen wirst:
  - `gripper_force`, `gripper_speed`
  - `grasp_height_above` (sicherer Annäherungsabstand)
  - `lift_height` (wie hoch gehoben werden soll)
  - Bewegungs-Geschwindigkeiten in `move_to_position()`

Sicherheits-Hinweis: Immer `enable_gripper=False` testen (nur Bildverarbeitung), bevor automatische Greifsequenzen ablaufen.

---

**JSON-Formate und Speicherorte**
- `STORAGE/save_contours.json` — Liste von Objekten {"id": i, "contour": [[x,y],...]}
- `STORAGE/block_info.json` — Zentroid-Infos [{"id":0, "cx":..., "cy":..., "area": ...}, ...]
- `STORAGE/block_infos.json` — erweiterte Infos inkl. `angle`, `main_axis_x`, `main_axis_y`, `center` (String/Array)

Wenn du ein anderes Format brauchst, passe `CODE_RED_FKT.save_contours()` und `load_contours_from_json()` an.

---

**Fehlerbehebung & Diagnose**

1) Greifer nicht erreichbar
   - `python test_xarm_connection.py` prüfen — zeigt SDK-Status und ob Verbindung zum Port funktioniert
   - Prüfe XArm-IP, Kabel, Power, und ob PC im gleichen Subnetz ist
   - Wenn Port `5001` nicht erreichbar: ping/arp/ifconfig prüfen

2) Keine Konturen / schlechte Segmentierung
   - Prüfe `Depth_filter` Bereich (min/max)
   - Schaue `cv2.imshow` Fenster: `Done Filter`, `Edges` — sind Kanten sichtbar?
   - Tilt / Beleuchtung beeinflusst: passe `CLAHE` und `BiBlur` Parameter an

3) Falsche Weltkoordinaten
   - Prüfe `coord_calc.CameraCalibration` Werte (`fx, fy, cx, cy`) und `camera_offset_z`
   - Verwende einen Marker bekannter Größe an Position (X,Y,Z) um Kalibrierung zu verifizieren

4) JSON-Fehler beim Laden
   - Prüfe, ob `STORAGE/*.json` gültig sind (JSON syntax). `load_contours_from_json()` erwartet Liste von Objekten.

---

**Empfohlene Start-Parameter (zum sofortigen Testen)**
- `filterdepth=(0, 15000)` mm — erweiterte Tiefenbereich für bessere Autorange
- `analysze_contour` min_area = 600 (optimiert für sensiblere Detektion)
- `CLAHE` clipLimit=2.5, tileGrid=(8,8) — sanftere Kontrastübergänge
- `BiBlur` d=7, sigmaColor=85, sigmaSpace=85
- Canny adaptive sigma=0.5 (fallback 25..120) — aggressivere Kantenerkennung
- `MedianBlurr` mit automatischer Validierung auf ungerade Kernel-Größe

---

## **Status-Update Februar 2026**

### Durchgeführte Optimierungen

**Filter-Parameter angepasst (10.02.2026):**

1. **Bilateral Blur Optimization**
   - Alte Parameter: d=9, sigmaColor=75, sigmaSpace=75
   - Neue Parameter: d=7, sigmaColor=85, sigmaSpace=85
   - Effekt: Schnellere Verarbeitung mit besserer Rauschunterdrückung

2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**
   - Alte Parameter: clipLimit=3.0, tileGridSize=(4,4)
   - Neue Parameter: clipLimit=2.5, tileGridSize=(8,8)
   - Effekt: Bessere Balance zwischen Kontrasterhöhung und Artefaktvermeidung, sanftere Übergänge

3. **Median Blur**
   - Neue Funktion: Automatische Validierung der Kernel-Größe (muss ungerade sein)
   - Sicherstellt OpenCV-Kompatibilität

4. **Canny Edge Detection**
   - Alte Parameter: sigma=0.33, fallback 30..120
   - Neue Parameter: sigma=0.5, fallback 25..120
   - Effekt: Aggressivere und robustere Kantenerkennung

5. **Kontur-Filterung (min_area)**
   - Alte Parameter: min_area=500
   - Neue Parameter: min_area=800 → dann 600
   - Effekt: Robustere Objekterkennung, sensibel gegenüber kleineren Objekten

6. **Tiefenbereich (filterdepth)**
   - Alte Parameter: (10, 10000) mm
   - Neue Parameter: (0, 15000) mm
   - Effekt: Erweiterte Autorange für größere Objekte und weitere Entfernungen

### Test-Ergebnisse

**Datum: 10.02.2026, ~14:00 Uhr**
- Programm gestartet mit neuen Parametern
- **Erfolg**: Block-Kantenerkennung funktioniert!
- Erste 12 Frames: **0 Konturen erkannt** (nur Tischoberfläche erkannt)
- Frame 13: **1 Kontur erkannt** → Block detektiert
- Block-Daten:
  - ID: 0
  - Center: [624, 430] (Pixel)
  - Angle: 44.7°
  - Tiefe: ~930 mm

**Probleme gefunden:**
- Greif-Operation schlägt mit Fehler ab: "float() argument must be a string or a real number, not 'list'"
  - Problem liegt in der Koordinaten-Konvertierung
  - Wird in nächster Iteration behoben

### Dateien, die geändert wurden

1. **CODE_RED_FKT.py**
   - `BiBlur_Fkt()`: Parameter optimiert
   - `CLAHE_Filter()`: clipLimit und tileGridSize angepasst
   - `MedianBlurr()`: Kernel-Validierung hinzugefügt
   - `analysze_contour()`: min_area von 500→800→600 angepasst

2. **proc_pipe.py**
   - Canny-Schwellen: sigma von 0.33→0.4→0.5 erhöht
   - Fallback-Werte: 30..120 → 40..130 → 25..120
   - `min_area Differenz`-Check: 20→25

3. **CODE_RED_MAIN.py**
   - `filterdepth`: (10,10000) → (0,15000) mm

### Nächste Schritte

1. **Koordinaten-Bug beheben** in `block_gripper.py` oder `CODE_RED_Cobot.py`
   - Float-Konvertierung bei Greiferposition überprüfen
   - Liste statt Scalar in Position erhalten

2. **Weitere Filter-Optimierung**
   - Eventuell min_area noch weiter reduzieren (aktuell 600)
   - Median-Blur-Größe experimentell justieren (aktuell 3)

3. **Stabilität**
   - Mehrere Blöcke gleichzeitig erkennen und greifen
   - Fehlertoleranz bei schlechten Lichtverhältnissen

4. **Performance**
   - Frame-Rate monitoren (aktuell ~30 FPS)
   - Tiefenbild-Filterung optimieren

---

## **Aktuelle Situation (Kurzzusammenfassung)**

✓ **Funktioniert:**
- RealSense-Kamera-Integration
- Bildverarbeitungs-Pipeline (Filter → Kanten → Konturen)
- Block-Detektion via Kantenerkennung
- Tiefenbereich-Filtering
- Orientierungsberechnung
- XArm6-Verbindung

✗ **Nicht getestet / Probleme:**
- Greifen (Koordinatentransformation fehlerhaft)
- Mehrfach-Block-Greifen
- Edge-Cases (schlechte Beleuchtung, Okklusion)

**Empfohlene nächste Aktion:** Koordinaten-Bug in Greif-Routine beheben und dann vollständigen Pick-and-Place-Zyklus testen.

---

Weiteres / Verbesserungsideen
- Mache ein kleines UI (Tkinter/Flask/Vue) um Filterparam. live zu justieren
- Füge Logging (rotating file handler) statt nur print-Statements
- Schreibe Unit-Tests für: Contour-Parsing, Centroid-Berechnung, Pixel→Welt Konverter
- Kalibrierungs-Routine: ArUco oder Checkerboard für exakte fx,fy,cx,cy und `camera_offset_z`
- Sicherheits-Stop und Soft-Limits in Gripper-Routine (current & force checks)

---

Dateien, die ich erstellt/geändert habe: `README.md` (diese Datei), Anpassungen an `CODE_RED_FKT.py` und `proc_pipe.py` für verbesserte Standard-Parameter.

