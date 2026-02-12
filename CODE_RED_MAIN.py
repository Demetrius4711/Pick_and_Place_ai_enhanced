import CODE_RED_PIPE as cdp
import CODE_RED_FKT as cdf
import proc_pipe as pp
import cam_pipeline as cp 
import block_gripper as bg

# Initialisiere Greifer einmalig um Position auszulesen und weiterzugeben
gripper = bg.XArmBlockGripper(enable_auto_connect=True)
if gripper.arm:
    cobot_pos = gripper.get_current_position()
    print(f"✓ Cobot-Position aus Feedback: {cobot_pos}")
else:
    print("⚠️  Cobot nicht erreichbar - nutze Fallback-Position (0, 0, 0)")
    cobot_pos = (0, 0, 0)

# ===== Tiefenfilter dynamisch aus Cobot-Z berechnen =====
# Z=0 des Roboters = Tischhöhe (Greifklauen-Ende)
# Kamera sitzt 160mm ÜBER den Greifklauen, 70mm DAVOR
# → Kamera-Höhe über Tisch = cobot_z + 160
# → Tiefe zum Tisch         = cobot_z + 160
# → Tiefe zu Objekt (Höhe h) = (cobot_z + 160) - h
CAMERA_OFFSET_Z = 456    # mm (kalibriert: Kamera-zu-TCP Tiefe bei Offset-Messung)
MIN_OBJECT_HEIGHT = 10   # mm (unter 10mm = Tischrauschen ignorieren)
MAX_OBJECT_HEIGHT = 200  # mm (maximale erwartete Block-Höhe)

table_depth = cobot_pos[2] + CAMERA_OFFSET_Z  # Tiefe von Kamera zum Tisch
min_depth = max(0, table_depth - MAX_OBJECT_HEIGHT)  # höchste Blöcke = nächste Tiefe
max_depth = max(0, table_depth - MIN_OBJECT_HEIGHT)   # flachste Blöcke = weiteste Tiefe

print(f"📐 Cobot Z={cobot_pos[2]:.0f}mm → Kamera {table_depth:.0f}mm über Tisch")
print(f"📐 Tiefenfilter: {min_depth:.0f}mm – {max_depth:.0f}mm (Objekte {MIN_OBJECT_HEIGHT}–{MAX_OBJECT_HEIGHT}mm hoch)")

if max_depth <= 0:
    print("⚠️  Cobot zu niedrig für Tiefenfilter! Fallback: kein Filter (0–15000mm)")
    min_depth, max_depth = 0, 15000

# Starte Pipeline — existierende Gripper-Instanz wird übergeben (keine Doppel-Verbindung)
cp.CamCall(
    S=50,                           # Dauer in Sekunden
    filterdepth=(min_depth, max_depth),  # Dynamischer Tiefenbereich
    enable_gripper=True,            # Greifen aktivieren
    cobot_position=cobot_pos,        # Aktuelle Cobot-Position aus Feedback
    gripper_instance=gripper         # Existierende Gripper-Instanz weitergeben
)


#cdp.CamCall(20)

# legacy if/else for sample data
#else: 
#    Frame = cdf.Single_Frame_input()
#   conturenbild = cdp.SingleFrameProcessing(Frame)
#  cdf.show_img(conturenbild)


