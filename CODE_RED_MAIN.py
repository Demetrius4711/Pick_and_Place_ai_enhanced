import CODE_RED_PIPE as cdp
import CODE_RED_FKT as cdf
import proc_pipe as pp
import cam_pipeline as cp 

# Case = cdf.imgOrReal()

#cdf.clear_json_file()

# Starte Pipeline mit automatischem Greifen
cp.CamCall(
    S=50,                           # Dauer in Sekunden
    filterdepth=(0, 15000),          # Tiefenbereich in mm - erweitert für größere Autorange
    enable_gripper=True,            # Greifen aktivieren
    cobot_position=(35  , 346, 290)        # Aktuelle Cobot-Position
)


#cdp.CamCall(20)

# legacy if/else for sample data
#else: 
#    Frame = cdf.Single_Frame_input()
#   conturenbild = cdp.SingleFrameProcessing(Frame)
#  cdf.show_img(conturenbild)

