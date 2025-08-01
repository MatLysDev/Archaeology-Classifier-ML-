import torch
import torchvision
import cv2

def importCheck():
    print("✅ Torch version:", torch.__version__)
    print("✅ Torchvision version:", torchvision.__version__)
    print("✅ OpenCV version:", cv2.__version__)

importCheck()