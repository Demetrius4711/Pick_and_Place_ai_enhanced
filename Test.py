import CODE_RED_PIPE as cdp
import CODE_RED_FKT as cdf
import CODE_RED_Orientierung as cdo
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
import json

block_info = cdo.load_data("PICK-AND-PLACE/STORAGE/block_info.json")

print(type(data("")))