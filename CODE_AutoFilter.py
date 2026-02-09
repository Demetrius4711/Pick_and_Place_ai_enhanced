import CODE_RED_PIPE as cdp
import CODE_RED_FKT as cdf
from bayes_opt import BayesianOptimization
import cv2
import matplotlib  
import numpy as np
import os
import sys 
#import pyrealsense2 as rs
import xarm 
from xarm import XArmAPI
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


Img_for_Calibrate = cdp.getPictureforCalibrate()

def BayesianFilterOpt(Img_for_Calibrate):
    #gewählte Parameter:
    return 


